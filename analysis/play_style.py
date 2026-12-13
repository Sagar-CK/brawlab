r"""Self-destructs, move variety and weapon pickups, per model and bot level.

Reads per-game attack, weapon-visit, and low-damage-loss counts from either the
published replay archive (analysis/results/replay-metrics/games.csv.gz joined to
study-events.csv.gz) or separate skills/fights CSV exports. For each model and
group of bot levels this script shows:
    - Self-destruct share: fraction of lost lives where the policy had under 50 damage shortly
      before the knockout, a proxy for a fall or failed recovery (brawl_lab/state_arena.py).
    - Self-destructs per game.
    - Move variety: how evenly attacks are spread over the 10 attack types, given as
      "effective moves", 2 to the power of the entropy (in bits) of the attack mix.
      It is 10 when all types are used equally and 1 when only one type is used.
    - Weapon pickup rate: weapon visits (an unarmed stretch within 100 units of a
      resting or falling weapon) that end in a pickup, out of all weapon visits.

Shares and move variety pool all games before dividing, so games with more lives
lost, attacks or visits count for more. Each value gets a 95% range from the setup
bootstrap: setups are resampled within each bot level, keeping both fighter slots
together.

Usage:
    uv run --no-project --with numpy python analysis/play_style.py \
        --games analysis/results/replay-metrics/games.csv.gz \
        --events analysis/results/replay-metrics/study-events.csv.gz \
        --suite "700-game bank" \
        imitation=w256-h32-entity-s101-4h ppo2048=ppo2048 ppo4096=ppo4096 [--out style.json]
"""

from __future__ import annotations

import argparse
import csv
import gzip
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from move_variety import effective_moves

# arena_eval_utils.py sits next to this file; running the script puts this folder
# on sys.path.
from arena_eval_utils import (
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    BOT_LEVEL_NAMES,
    POLICY_SLOTS,
    ModelMatches,
    SetupsByLevel,
    add_out_argument,
    bot_level_groups,
    draw_setup_weights,
    parse_model_argument,
    percentile_range,
    read_source_rows,
    save_json,
    setups_by_level,
)

# A value with its 95% range: "value", "low" and "high".
RangedValue = dict[str, float]
# Everything reported for one model at one group of bot levels.
PlayStyle = dict[str, Any]
# Model name -> bot level group label -> its PlayStyle (None if no games).
StyleByModel = dict[str, dict[str, PlayStyle | None]]

# The attack types counted in skills-*.csv, one column each.
ATTACK_TYPES = (
    "neutral_light",
    "side_light",
    "down_light",
    "neutral_air",
    "side_air",
    "down_air",
    "recovery",
    "ground_pound",
    "signature",
    "other",
)

# Counts read from each file, besides the attack types.
SKILLS_COUNTS = ("self_destructs", "lives_lost")
FIGHTS_COUNTS = ("weapon_visits", "weapon_pickups")

# Printed sections, in order: (key in PlayStyle, title).
SECTIONS: list[tuple[str, str]] = [
    (
        "self_destruct_share",
        "Self-destruct share: self-destructs / lives lost [95% range]",
    ),
    ("self_destructs_per_game", "Self-destructs per game [95% range]"),
    ("move_variety", "Move variety: effective moves, out of 10 [95% range]"),
    (
        "weapon_pickup_rate",
        "Weapon pickup rate: pickups / weapon visits [95% range]",
    ),
]

# Width of one model's column in the printed tables.
MODEL_COLUMN_WIDTH = 24


def load_style_games(skills: Path, fights: Path, arm: str) -> ModelMatches:
    """Load one model's per-game counts from both files and join them.

    Args:
        skills: A skills-*.csv file.
        fights: The fights-*.csv file of the same games.
        arm: The value of the "games" column that selects the model.

    Returns:
        The model's games keyed by (setup ID, policy slot). Each holds "level" and
        the counts in ATTACK_TYPES, SKILLS_COUNTS and FIGHTS_COUNTS.

    Raises:
        ValueError: If the two files hold different games, a game appears twice, a
            setup is missing a slot, or a setup's two games differ in level.
    """
    games: ModelMatches = {}
    for path, columns in (
        (skills, ATTACK_TYPES + SKILLS_COUNTS),
        (fights, FIGHTS_COUNTS),
    ):
        seen: set[tuple[str, int]] = set()
        for row in read_source_rows(f"{path}@{arm}"):
            key = (row["setup_id"], int(row["policy_slot"]))
            if key in seen:
                raise ValueError(f"{path}: duplicate game {key}")
            seen.add(key)
            game = games.setdefault(key, {"level": int(row["level"])})
            if game["level"] != int(row["level"]):
                raise ValueError(f"{path}: game {key} has another level")
            game.update({column: int(row[column]) for column in columns})
        if seen != set(games):
            raise ValueError(f"{skills} and {fights} hold different games for {arm}")

    for setup in {setup for setup, _ in games}:
        slots = [games.get((setup, slot)) for slot in POLICY_SLOTS]
        if None in slots:
            raise ValueError(f"{skills}: setup {setup} is missing a slot")
        if slots[0]["level"] != slots[1]["level"]:
            raise ValueError(f"{skills}: setup {setup} differs between slots")
    return games


def _open_csv(path: Path):
    return gzip.open(path, "rt", newline="") if path.suffix == ".gz" else path.open(newline="")


def load_replay_style_games(
    games_path: Path, events_path: Path, suite: str, policy: str
) -> ModelMatches:
    """Load one policy's per-game counts from replay-metrics games and event tables."""
    level_by_name = {name: level for level, name in BOT_LEVEL_NAMES.items()}
    with _open_csv(events_path) as stream:
        events = {row["recording"]: row for row in csv.DictReader(stream)}

    games: ModelMatches = {}
    with _open_csv(games_path) as stream:
        for row in csv.DictReader(stream):
            if row.get("phase", "evaluation") != "evaluation":
                continue
            if row["suite"] != suite or row["policy"] != policy:
                continue
            event = events.get(row["recording"])
            if event is None:
                raise ValueError(f"{events_path}: missing events for {row['recording']}")
            key = (row["setup_id"], int(row["slot"]))
            if key in games:
                raise ValueError(f"{games_path}: duplicate game {key}")
            game: dict[str, Any] = {
                "level": level_by_name[row["opponent"]],
                "lives_lost": int(row["stocks_lost"]),
                "self_destructs": int(event["self_destructs"]),
            }
            for column in ATTACK_TYPES + FIGHTS_COUNTS:
                game[column] = int(event[column])
            games[key] = game

    if not games:
        raise ValueError(f"{games_path}: no games for suite {suite!r} policy {policy!r}")
    for setup in {setup for setup, _ in games}:
        slots = [games.get((setup, slot)) for slot in POLICY_SLOTS]
        if None in slots:
            raise ValueError(f"{games_path}: setup {setup} is missing a slot")
        if slots[0]["level"] != slots[1]["level"]:
            raise ValueError(f"{games_path}: setup {setup} differs between slots")
    return games


def setup_counts(
    games: ModelMatches, setups: SetupsByLevel, columns: tuple[str, ...]
) -> np.ndarray:
    """Sum counts per setup over its two fighter slots.

    Args:
        games: One model's games.
        setups: The setups per level.
        columns: The counts to sum.

    Returns:
        An array of shape (setups, columns), ordered by level and setup ID.
    """
    return np.array(
        [
            [sum(games[setup, slot][c] for slot in POLICY_SLOTS) for c in columns]
            for level_setups in setups.values()
            for setup in level_setups
        ],
        dtype=float,
    )


def ranged(
    statistic: Callable[[np.ndarray], np.ndarray],
    counts: np.ndarray,
    weights: np.ndarray,
) -> RangedValue | None:
    """Compute a statistic of pooled counts, with its 95% bootstrap range.

    Args:
        statistic: Maps pooled counts (last axis: the columns of counts) to a value.
        counts: Counts per setup, shape (setups, columns).
        weights: Bootstrap weights from draw_setup_weights, shape (samples, setups).

    Returns:
        A dict with "value", "low" and "high", or None when the statistic is
        undefined on the actual games. Resamples where it is undefined are dropped.
    """
    value = statistic(counts.sum(axis=0))
    if not np.isfinite(value):
        return None
    resampled = statistic(weights @ counts)
    low, high = percentile_range(resampled[np.isfinite(resampled)])
    return {"value": float(value), "low": low, "high": high}


def ratio(pooled: np.ndarray) -> np.ndarray:
    """Divide the first pooled count by the second; NaN when the second is 0.

    Args:
        pooled: Pooled counts with two columns in the last axis.

    Returns:
        The ratio for each row.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(pooled[..., 1] > 0, pooled[..., 0] / pooled[..., 1], np.nan)


def play_style(
    games: ModelMatches,
    levels: list[int],
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> PlayStyle | None:
    """Compute every reported quantity for one model at some bot levels.

    Args:
        games: One model's games, from load_style_games.
        levels: Bot levels to include.
        samples: Number of bootstrap samples.
        seed: Random seed, so the result is reproducible.

    Returns:
        A dict with "games", the totals "self_destructs", "lives_lost",
        "weapon_pickups" and "weapon_visits", "attack_shares" (each attack type's
        share of all attacks), and a RangedValue (or None if undefined) for each
        key in SECTIONS. None when the model has no games at these levels.
    """
    setups = setups_by_level(games, levels)
    if not setups:
        return None
    weights = draw_setup_weights(np.random.default_rng(seed), setups, samples)
    lives = setup_counts(games, setups, SKILLS_COUNTS)
    visits = setup_counts(games, setups, ("weapon_pickups", "weapon_visits"))
    attacks = setup_counts(games, setups, ATTACK_TYPES)
    games_per_setup = len(POLICY_SLOTS)

    attack_totals = attacks.sum(axis=0)
    return {
        "games": games_per_setup * len(lives),
        "self_destructs": int(lives[:, 0].sum()),
        "lives_lost": int(lives[:, 1].sum()),
        "weapon_pickups": int(visits[:, 0].sum()),
        "weapon_visits": int(visits[:, 1].sum()),
        "attack_shares": {
            name: float(count / attack_totals.sum()) if attack_totals.sum() else 0.0
            for name, count in zip(ATTACK_TYPES, attack_totals, strict=True)
        },
        "self_destruct_share": ranged(ratio, lives, weights),
        "self_destructs_per_game": ranged(
            # Weights average over setups; each setup holds two games.
            lambda pooled: pooled[..., 0] / pooled[..., 1],
            np.column_stack([lives[:, 0], np.full(len(lives), games_per_setup)]),
            weights,
        ),
        "move_variety": ranged(effective_moves, attacks, weights),
        "weapon_pickup_rate": ranged(ratio, visits, weights),
    }


def style_by_level(
    games_by_model: dict[str, ModelMatches],
    level_names: dict[int, str] = BOT_LEVEL_NAMES,
    samples: int = BOOTSTRAP_SAMPLES,
) -> StyleByModel:
    """Compute the play style for every model and group of bot levels.

    Args:
        games_by_model: Games of each model, keyed by model name (in display order).
        level_names: Bot levels to report, mapping level number to its display name.
        samples: Number of bootstrap samples.

    Returns:
        A nested dict: model name -> level group label -> the output of play_style.
    """
    groups = bot_level_groups(level_names)
    return {
        model: {label: play_style(games, levels, samples) for label, levels in groups}
        for model, games in games_by_model.items()
    }


def format_cell(key: str, style: PlayStyle | None) -> str:
    """Format one quantity for the printed tables.

    Args:
        key: A section key from SECTIONS.
        style: The output of play_style, or None when there were no games.

    Returns:
        A string such as "30% [25-35] (103/342)", "5.9 [5.7-6.1]" or "-" when there
        is nothing to show.
    """
    if style is None or style[key] is None:
        return "-"
    value, low, high = (style[key][end] for end in ("value", "low", "high"))
    if key == "self_destruct_share":
        return (
            f"{100 * value:.0f}% [{100 * low:.0f}-{100 * high:.0f}]"
            f" ({style['self_destructs']}/{style['lives_lost']})"
        )
    if key == "weapon_pickup_rate":
        return f"{100 * value:.0f}% [{100 * low:.0f}-{100 * high:.0f}]"
    if key == "self_destructs_per_game":
        return f"{value:.2f} [{low:.2f}-{high:.2f}]"
    return f"{value:.1f} [{low:.1f}-{high:.1f}]"


def style_table_lines(style: StyleByModel) -> list[str]:
    """Build the printed tables: one per quantity, one column per model.

    Args:
        style: The output of style_by_level.

    Returns:
        The lines of all tables, each table headed by its title.
    """
    models = list(style)
    # Every model has the same groups, in the same order, so take them from the first.
    labels = list(next(iter(style.values()))) if style else []

    lines: list[str] = []
    for key, title in SECTIONS:
        if lines:
            lines.append("")
        lines.append(title)
        lines.append(
            f"{'':<12}" + "".join(f"{m:>{MODEL_COLUMN_WIDTH}}" for m in models)
        )
        for label in labels:
            cells = [format_cell(key, style[model][label]) for model in models]
            lines.append(
                f"{label:<12}" + "".join(f"{c:>{MODEL_COLUMN_WIDTH}}" for c in cells)
            )
    return lines


def save_style_json(style: StyleByModel, path: Path) -> None:
    """Save the play style numbers and their ranges as JSON.

    Args:
        style: The output of style_by_level.
        path: The JSON file to write; its parent folders are created if needed.
    """
    save_json(
        {
            "confidence": 0.95,
            "interval": f"setup bootstrap within levels, {BOOTSTRAP_SAMPLES} samples",
            "attack_types": list(ATTACK_TYPES),
            "models": style,
        },
        path,
    )


def main() -> None:
    """Parse the command line, print the tables and optionally save them."""
    parser = argparse.ArgumentParser(
        description="Self-destructs, move variety and weapon pickups per model."
    )
    parser.add_argument("--games", type=Path, help="replay-metrics games.csv.gz")
    parser.add_argument("--events", type=Path, help="replay-metrics study-events.csv.gz")
    parser.add_argument("--suite", help='suite name in games.csv.gz (e.g. "700-game bank")')
    parser.add_argument("--skills", type=Path, help="legacy skills-*.csv file")
    parser.add_argument("--fights", type=Path, help="legacy fights-*.csv of the same games")
    parser.add_argument(
        "models",
        nargs="+",
        type=parse_model_argument,
        metavar="NAME=POLICY",
        help="a model's display name and policy/arm identifier",
    )
    add_out_argument(parser)
    args = parser.parse_args()

    names = [name for name, _ in args.models]
    if len(set(names)) != len(names):
        parser.error(f"model names must be unique, got {names}")
    if args.games or args.events or args.suite:
        if not (args.games and args.events and args.suite):
            parser.error("--games, --events, and --suite must be given together")
        games_by_model = {
            name: load_replay_style_games(args.games, args.events, args.suite, arm)
            for name, arm in args.models
        }
    elif args.skills and args.fights:
        games_by_model = {
            name: load_style_games(args.skills, args.fights, arm)
            for name, arm in args.models
        }
    else:
        parser.error("provide either --games/--events/--suite or --skills/--fights")
    style = style_by_level(games_by_model)
    print("\n".join(style_table_lines(style)))

    if args.out:
        save_style_json(style, args.out)
        print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
