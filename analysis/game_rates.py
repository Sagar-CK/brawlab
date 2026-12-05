r"""How games are won and lost, beyond points, per model and bot level.

For each model and group of bot levels this script shows:
    - Time-limit rate: share of games that reached the 480-second limit.
    - Clean-win rate: share of games won without losing a single life.
    - Close-game rate: share of games that end with the two fighters at most one
      life apart, draws included (the definition in replay-metrics/README.md).
    - Damage per kill: total damage dealt divided by total lives taken. Lower means
      the policy finishes kills sooner.
    - Slot gap: points per game from slot 0 minus points per game from slot 1. Every
      setup is played from both slots, so a large gap means the policy depends on
      one side (and so one character or starting position).
    - Decision time: the median, over games, of each game's median time per policy
      decision, in milliseconds. Shown only when every game recorded it.

Rates, damage per kill and the slot gap get a 95% range from the setup bootstrap:
setups are resampled within each bot level, keeping both fighter slots together.
As in win_rate_ranges.py, a range cannot see outcomes that never happened.

Usage:
    uv run --no-project --with numpy python analysis/game_rates.py \
        NAME=SOURCE[,SOURCE...] [NAME=SOURCE ...] [--out rates.json]

Any number of models can be given; each gets its own column. Sources are described in
paired_model_gaps.py. --out also saves the numbers as JSON.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

# arena_eval_utils.py sits next to this file; running the script puts this folder
# on sys.path.
from arena_eval_utils import (
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    BOT_LEVEL_NAMES,
    OUTCOME_POINTS,
    POLICY_SLOTS,
    TIME_CAP_SECONDS,
    ArenaMatch,
    ModelMatches,
    SetupsByLevel,
    add_models_argument,
    add_out_argument,
    bot_level_groups,
    draw_setup_weights,
    load_matches_by_model,
    percentile_range,
    save_json,
    setups_by_level,
)

# A value with its 95% range: "value", "low" and "high".
RangedValue = dict[str, float]
# Everything reported for one model at one group of bot levels.
GameRates = dict[str, Any]
# Model name -> bot level group label -> its GameRates (None if no games).
RatesByModel = dict[str, dict[str, GameRates | None]]

# Whether a game counts towards each rate.
GAME_SHARES: dict[str, Callable[[ArenaMatch], bool]] = {
    "time_limit_rate": lambda match: match["seconds"] >= TIME_CAP_SECONDS,
    "clean_win_rate": lambda match: (
        match["outcome"] == "win" and match["stocks_lost"] == 0
    ),
    "close_game_rate": lambda match: (
        abs(match["stocks_taken"] - match["stocks_lost"]) <= 1
    ),
}

# Printed sections, in order: (key in GameRates, title).
SECTIONS: list[tuple[str, str]] = [
    ("time_limit_rate", "Time-limit rate: games that reached 480 s [95% range]"),
    ("clean_win_rate", "Clean-win rate: games won without losing a life [95% range]"),
    ("close_game_rate", "Close-game rate: games at most one life apart [95% range]"),
    ("damage_per_kill", "Damage per kill: damage dealt / lives taken [95% range]"),
    ("slot_gap", "Slot gap: points per game, slot 0 minus slot 1 [95% range]"),
    ("decision_ms", "Decision time: median ms per decision"),
]

# Width of one model's column in the printed tables.
MODEL_COLUMN_WIDTH = 26


def setup_means(
    matches: ModelMatches,
    setups: SetupsByLevel,
    value: Callable[[ArenaMatch], float],
) -> np.ndarray:
    """Tabulate one per-game value per setup, averaged over its two fighter slots.

    Args:
        matches: One model's games.
        setups: The setups per level.
        value: The per-game value.

    Returns:
        One value per setup, ordered by level and setup ID.
    """
    return np.array(
        [
            sum(value(matches[setup, slot]) for slot in POLICY_SLOTS)
            / len(POLICY_SLOTS)
            for level_setups in setups.values()
            for setup in level_setups
        ]
    )


def ranged(value: float, resampled: np.ndarray) -> RangedValue:
    """Pair a value with the 95% range of its bootstrap results.

    Args:
        value: The value measured on the actual games.
        resampled: One result per bootstrap sample; non-finite ones are dropped.

    Returns:
        A dict with "value", "low" and "high".
    """
    low, high = percentile_range(resampled[np.isfinite(resampled)])
    return {"value": float(value), "low": low, "high": high}


def game_rates(
    matches: ModelMatches,
    levels: list[int],
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> GameRates | None:
    """Compute every reported quantity for one model at some bot levels.

    Args:
        matches: One model's games.
        levels: Bot levels to include.
        samples: Number of bootstrap samples.
        seed: Random seed, so the result is reproducible.

    Returns:
        A dict with "games", a RangedValue for each of GAME_SHARES,
        "damage_per_kill" (a RangedValue, or None if no lives were taken),
        "slot_points" (points per game from each slot), "slot_gap" (a RangedValue)
        and "decision_ms" (None unless every game recorded it). None when the
        model has no games at these levels.
    """
    setups = setups_by_level(matches, levels)
    if not setups:
        return None
    weights = draw_setup_weights(np.random.default_rng(seed), setups, samples)
    games = [m for m in matches.values() if m["level"] in levels]

    result: GameRates = {"games": len(games)}
    for name, counts in GAME_SHARES.items():
        values = setup_means(matches, setups, lambda m, c=counts: float(c(m)))
        result[name] = ranged(values.mean(), weights @ values)

    damage = setup_means(matches, setups, lambda m: m["damage_dealt"])
    kills = setup_means(matches, setups, lambda m: m["stocks_taken"])
    if kills.sum() > 0:
        resampled_kills = weights @ kills
        with np.errstate(divide="ignore", invalid="ignore"):
            resampled = np.where(
                resampled_kills > 0, (weights @ damage) / resampled_kills, np.nan
            )
        result["damage_per_kill"] = ranged(damage.sum() / kills.sum(), resampled)
    else:
        result["damage_per_kill"] = None

    slot_points = {
        slot: setup_means(
            matches,
            setups,
            # Doubled, since setup_means halves over the two slots.
            lambda m, s=slot: 2 * OUTCOME_POINTS[m["outcome"]] * (m["policy_slot"] == s),
        )
        for slot in POLICY_SLOTS
    }
    result["slot_points"] = {
        f"slot_{slot}": float(points.mean()) for slot, points in slot_points.items()
    }
    gap = slot_points[0] - slot_points[1]
    result["slot_gap"] = ranged(gap.mean(), weights @ gap)

    decision_ms = [m["decision_ms"] for m in games]
    result["decision_ms"] = (
        None if None in decision_ms else float(np.median(decision_ms))
    )
    return result


def rates_by_level(
    matches_by_model: dict[str, ModelMatches],
    level_names: dict[int, str] = BOT_LEVEL_NAMES,
    samples: int = BOOTSTRAP_SAMPLES,
) -> RatesByModel:
    """Compute the game rates for every model and group of bot levels.

    Args:
        matches_by_model: Games of each model, keyed by model name (in display order).
        level_names: Bot levels to report, mapping level number to its display name.
        samples: Number of bootstrap samples.

    Returns:
        A nested dict: model name -> level group label -> the output of game_rates.
    """
    groups = bot_level_groups(level_names)
    return {
        model: {label: game_rates(matches, levels, samples) for label, levels in groups}
        for model, matches in matches_by_model.items()
    }


def format_cell(key: str, rates: GameRates | None) -> str:
    """Format one quantity for the printed tables.

    Args:
        key: A section key from SECTIONS.
        rates: The output of game_rates, or None when there were no games.

    Returns:
        A string such as "34% [25-43]", "+0.04 [-0.02, +0.10]" or "-" when there
        is nothing to show.
    """
    if rates is None or rates[key] is None:
        return "-"
    if key == "decision_ms":
        return f"{rates[key]:.1f}"
    value, low, high = (rates[key][end] for end in ("value", "low", "high"))
    if key in GAME_SHARES:
        return f"{100 * value:.0f}% [{100 * low:.0f}-{100 * high:.0f}]"
    if key == "slot_gap":
        return f"{value:+.2f} [{low:+.2f}, {high:+.2f}]"
    return f"{value:.0f} [{low:.0f}-{high:.0f}]"


def rates_table_lines(rates: RatesByModel) -> list[str]:
    """Build the printed tables: one per quantity, one column per model.

    Args:
        rates: The output of rates_by_level.

    Returns:
        The lines of all tables, each table headed by its title.
    """
    models = list(rates)
    # Every model has the same groups, in the same order, so take them from the first.
    labels = list(next(iter(rates.values()))) if rates else []

    lines: list[str] = []
    for key, title in SECTIONS:
        if lines:
            lines.append("")
        lines.append(title)
        lines.append(f"{'':<12}" + "".join(f"{m:>{MODEL_COLUMN_WIDTH}}" for m in models))
        for label in labels:
            cells = [format_cell(key, rates[model][label]) for model in models]
            lines.append(
                f"{label:<12}" + "".join(f"{c:>{MODEL_COLUMN_WIDTH}}" for c in cells)
            )
    return lines


def save_rates_json(rates: RatesByModel, path: Path) -> None:
    """Save the game rates and their ranges as JSON.

    Args:
        rates: The output of rates_by_level.
        path: The JSON file to write; its parent folders are created if needed.
    """
    save_json(
        {
            "confidence": 0.95,
            "interval": f"setup bootstrap within levels, {BOOTSTRAP_SAMPLES} samples",
            "time_cap_seconds": TIME_CAP_SECONDS,
            "models": rates,
        },
        path,
    )


def main() -> None:
    """Parse the command line, print the tables and optionally save them."""
    parser = argparse.ArgumentParser(
        description="Time-limit, clean-win and close-game rates, damage per kill, "
        "slot gap and decision time for arena evaluations."
    )
    add_models_argument(
        parser, "a model's name and its results; the first is listed first"
    )
    add_out_argument(parser)
    args = parser.parse_args()

    rates = rates_by_level(load_matches_by_model(args.models))
    print("\n".join(rates_table_lines(rates)))

    if args.out:
        save_rates_json(rates, args.out)
        print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
