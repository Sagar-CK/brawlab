r"""Where damage and results disagree between two models on the same setups.

A model can gain match points while its net damage falls, for example by finishing
games sooner. For every pair of models and bot level this script shows:
    1. What changed: damage dealt, damage taken, net damage and game length, per game,
       and damage dealt and taken per minute of play. Each change is model minus
       baseline, with a 95% range from the paired setup bootstrap (setups resampled
       within each bot level, both fighter slots and both models kept together).
    2. Agreement: matched games (same setup and slot) counted by whether the match
       points and the net damage went up, stayed the same or went down.
    3. Games both models won: their number, and the mean changes within them. These
       games have the same result, so they show changes that points cannot.

Per-minute rates divide total damage by total time, so long games count for more than
in an average of per-game rates. Games stop at 480 seconds; the number that reached
this cap is shown, since their full length is unknown.

The numbers are descriptive: they show what changed, not why. The ranges are not
adjusted for multiple comparisons and do not cover variation between training runs.
Sections 2 and 3 are counts and means without ranges, and section 3 selects games by
their outcome.

Usage:
    uv run --no-project --with numpy python analysis/damage_vs_points.py \
        NAME=SOURCE[,SOURCE...] NAME=SOURCE [--all-pairs] [--out damage.json]

Sources are described in paired_model_gaps.py. The first model is the baseline;
--all-pairs compares every pair instead. --out also saves the numbers as JSON,
including a list of the games where points and net damage moved in opposite ways.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from typing import Any

import numpy as np

# arena_eval_utils.py sits next to this file; running the script puts this folder
# on sys.path.
from arena_eval_utils import (
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    BOT_LEVEL_NAMES,
    PER_MATCH_METRICS,
    POLICY_SLOTS,
    ArenaMatch,
    ModelMatches,
    SetupsByLevel,
    add_all_pairs_argument,
    add_models_argument,
    add_out_argument,
    baseline_model_pairs,
    bot_level_groups,
    common_setups,
    draw_setup_weights,
    load_matches_by_model,
    percentile_range,
    save_json,
)

# Both models' values and their change, for one quantity.
Change = dict[str, Any]
# Everything reported for one pair of models at one group of bot levels.
PairReport = dict[str, Any]

# Games are stopped at this length.
TIME_CAP_SECONDS = 480

# Differences smaller than this count as no change.
TOLERANCE = 1e-9

# Per-game quantities whose average changes are shown.
PER_GAME: dict[str, Callable[[ArenaMatch], float]] = {
    "damage_dealt": lambda match: match["damage_dealt"],
    "damage_taken": lambda match: match["damage_taken"],
    "net_damage": PER_MATCH_METRICS["net_damage"],
    "seconds": lambda match: match["seconds"],
}

# Rate name -> the per-game quantity it divides by the minutes played.
PER_MINUTE: dict[str, str] = {
    "dealt_per_minute": "damage_dealt",
    "taken_per_minute": "damage_taken",
}

# Row titles of the printed table of changes.
CHANGE_TITLES: dict[str, str] = {
    "damage_dealt": "Damage dealt/game",
    "damage_taken": "Damage taken/game",
    "net_damage": "Net damage/game",
    "seconds": "Seconds/game",
    "dealt_per_minute": "Damage dealt/min",
    "taken_per_minute": "Damage taken/min",
}

# How a quantity moved from the baseline to the model.
DIRECTIONS = ("up", "same", "down")


def direction(difference: float) -> str:
    """Name the direction of a difference.

    Args:
        difference: Model value minus baseline value.

    Returns:
        "up", "same" or "down".
    """
    if abs(difference) <= TOLERANCE:
        return "same"
    return "up" if difference > 0 else "down"


def setup_means(
    matches: ModelMatches, setups: SetupsByLevel, value: Callable[[ArenaMatch], float]
) -> np.ndarray:
    """Average a per-game quantity over each setup's two fighter slots.

    Args:
        matches: One model's games.
        setups: The setups per level, from common_setups.
        value: Computes the quantity from one game.

    Returns:
        One value per setup, ordered by level and setup ID.
    """
    return np.array(
        [
            np.mean([value(matches[setup, slot]) for slot in POLICY_SLOTS])
            for level_setups in setups.values()
            for setup in level_setups
        ]
    )


def change_entry(baseline: float, model: float, resampled: np.ndarray) -> Change:
    """Collect one quantity's values, change and 95% range.

    Args:
        baseline: The baseline's value.
        model: The model's value.
        resampled: The change in each bootstrap sample.

    Returns:
        A dict with "baseline", "model", "change", "low", "high" and "significant"
        (the range excludes 0, unadjusted).
    """
    low, high = percentile_range(resampled)
    return {
        "baseline": float(baseline),
        "model": float(model),
        "change": float(model - baseline),
        "low": low,
        "high": high,
        "significant": low > 0 or high < 0,
    }


def component_changes(
    baseline_matches: ModelMatches,
    model_matches: ModelMatches,
    setups: SetupsByLevel,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Change]:
    """Compute the changes in damage, game length and damage rates.

    Args:
        baseline_matches: The baseline model's games.
        model_matches: The compared model's games.
        setups: The setups per level, played by both.
        samples: Number of bootstrap samples.
        seed: Random seed, so the result is reproducible.

    Returns:
        A Change for every key of CHANGE_TITLES.

    Raises:
        ValueError: If a game's recorded length is not above 0.
    """
    sides = [baseline_matches, model_matches]
    values = [
        {name: setup_means(side, setups, value) for name, value in PER_GAME.items()}
        for side in sides
    ]
    if any(
        side[setup, slot]["seconds"] <= 0
        for side in sides
        for level_setups in setups.values()
        for setup in level_setups
        for slot in POLICY_SLOTS
    ):
        raise ValueError("game lengths must be above 0 seconds")

    weights = draw_setup_weights(np.random.default_rng(seed), setups, samples)
    base, new = values
    changes = {
        name: change_entry(
            base[name].mean(), new[name].mean(), weights @ (new[name] - base[name])
        )
        for name in PER_GAME
    }
    for name, quantity in PER_MINUTE.items():
        # A rate is total damage over total minutes, also within each resample.
        rates = [60 * v[quantity].mean() / v["seconds"].mean() for v in values]
        base_rates, new_rates = (
            60 * (weights @ v[quantity]) / (weights @ v["seconds"]) for v in values
        )
        changes[name] = change_entry(*rates, new_rates - base_rates)
    return changes


def agreement(
    baseline_matches: ModelMatches,
    model_matches: ModelMatches,
    setups: SetupsByLevel,
) -> tuple[dict[str, dict[str, int]], list[dict[str, Any]]]:
    """Compare the direction of points and net damage in every matched game.

    Args:
        baseline_matches: The baseline model's games.
        model_matches: The compared model's games.
        setups: The setups per level, played by both.

    Returns:
        (counts, opposites). counts[points direction][net damage direction] is the
        number of matched games. opposites lists the games whose points and net
        damage moved in opposite ways, with both changes.
    """
    counts = {points: dict.fromkeys(DIRECTIONS, 0) for points in DIRECTIONS}
    opposites: list[dict[str, Any]] = []
    for level, level_setups in setups.items():
        for setup in level_setups:
            for slot in POLICY_SLOTS:
                base, new = baseline_matches[setup, slot], model_matches[setup, slot]
                change = {
                    metric: PER_MATCH_METRICS[metric](new)
                    - PER_MATCH_METRICS[metric](base)
                    for metric in ("match_points", "net_damage")
                }
                points = direction(change["match_points"])
                damage = direction(change["net_damage"])
                counts[points][damage] += 1
                if {points, damage} == {"up", "down"}:
                    opposites.append(
                        {
                            "setup_id": setup,
                            "policy_slot": slot,
                            "level": level,
                            "baseline_outcome": base["outcome"],
                            "model_outcome": new["outcome"],
                            **{f"{name}_change": v for name, v in change.items()},
                        }
                    )
    return counts, opposites


def both_won_changes(
    baseline_matches: ModelMatches,
    model_matches: ModelMatches,
    setups: SetupsByLevel,
) -> dict[str, Any]:
    """Average the changes over the matched games that both models won.

    Args:
        baseline_matches: The baseline model's games.
        model_matches: The compared model's games.
        setups: The setups per level, played by both.

    Returns:
        A dict with "games", "model_faster" (games the model won in less time) and
        "mean_changes": one value per key of PER_GAME, or None when there are no
        such games.
    """
    won = [
        (baseline_matches[setup, slot], model_matches[setup, slot])
        for level_setups in setups.values()
        for setup in level_setups
        for slot in POLICY_SLOTS
        if baseline_matches[setup, slot]["outcome"] == "win"
        and model_matches[setup, slot]["outcome"] == "win"
    ]
    mean_changes = None
    if won:
        mean_changes = {
            name: float(np.mean([value(new) - value(base) for base, new in won]))
            for name, value in PER_GAME.items()
        }
    return {
        "games": len(won),
        "model_faster": sum(
            direction(new["seconds"] - base["seconds"]) == "down" for base, new in won
        ),
        "mean_changes": mean_changes,
    }


def capped_games(matches: ModelMatches, setups: SetupsByLevel) -> int:
    """Count the games that reached the time cap.

    Args:
        matches: One model's games.
        setups: The setups per level.

    Returns:
        The number of games at least TIME_CAP_SECONDS long.
    """
    return sum(
        matches[setup, slot]["seconds"] >= TIME_CAP_SECONDS
        for level_setups in setups.values()
        for setup in level_setups
        for slot in POLICY_SLOTS
    )


def pair_report(
    baseline_matches: ModelMatches,
    model_matches: ModelMatches,
    levels: list[int],
    samples: int = BOOTSTRAP_SAMPLES,
) -> PairReport | None:
    """Build all three sections for one pair of models at some bot levels.

    Args:
        baseline_matches: The baseline model's games.
        model_matches: The compared model's games.
        levels: Bot levels to include.
        samples: Number of bootstrap samples.

    Returns:
        A dict with "games" (per model), "capped" (baseline and model counts),
        "changes", "agreement", "opposite_games" and "both_won". None when neither
        model played these levels.
    """
    setups = common_setups([baseline_matches, model_matches], levels)
    if not setups:
        return None

    counts, opposites = agreement(baseline_matches, model_matches, setups)
    return {
        "games": len(POLICY_SLOTS) * sum(len(ids) for ids in setups.values()),
        "capped": {
            "baseline": capped_games(baseline_matches, setups),
            "model": capped_games(model_matches, setups),
        },
        "changes": component_changes(baseline_matches, model_matches, setups, samples),
        "agreement": counts,
        "opposite_games": opposites,
        "both_won": both_won_changes(baseline_matches, model_matches, setups),
    }


def report_lines(baseline: str, model: str, report: PairReport) -> list[str]:
    """Format one pair's report for printing.

    Args:
        baseline: The baseline's name.
        model: The compared model's name.
        report: The output of pair_report.

    Returns:
        The report's lines.
    """
    capped = report["capped"]
    lines = [
        f"{model} vs {baseline} ({report['games']} games each)",
        f"  Reached the time cap: {capped['baseline']} -> {capped['model']}",
        f"  {'':<20}{'Baseline':>10}{'Model':>10}   Change [95% range]",
    ]
    for name, title in CHANGE_TITLES.items():
        c = report["changes"][name]
        mark = "*" if c["significant"] else ""
        lines.append(
            f"  {title:<20}{c['baseline']:>10.1f}{c['model']:>10.1f}"
            f"   {c['change']:+.1f} [{c['low']:+.1f}, {c['high']:+.1f}]{mark}"
        )

    lines.append("  Matched games: rows are points, columns are net damage")
    lines.append(f"  {'':<20}" + "".join(f"{d:>10}" for d in DIRECTIONS))
    for points in DIRECTIONS:
        row = report["agreement"][points]
        lines.append(
            f"  {'points ' + points:<20}" + "".join(f"{row[d]:>10}" for d in DIRECTIONS)
        )

    won = report["both_won"]
    line = f"  Both won: {won['games']} games"
    if won["mean_changes"] is not None:
        change = won["mean_changes"]
        line += (
            f", model faster in {won['model_faster']}; mean change: "
            f"{change['seconds']:+.1f} s, dealt {change['damage_dealt']:+.1f}, "
            f"taken {change['damage_taken']:+.1f}, net {change['net_damage']:+.1f}"
        )
    lines.append(line)
    return lines


def main() -> None:
    """Parse the command line, print every report and optionally save them."""
    parser = argparse.ArgumentParser(
        description="Where damage and results disagree between models."
    )
    add_models_argument(
        parser, "a model's name and its results; the first is the baseline"
    )
    add_all_pairs_argument(parser)
    add_out_argument(parser)
    args = parser.parse_args()
    if len(args.models) < 2:
        parser.error("give at least two models to compare")

    models = load_matches_by_model(args.models)
    groups = bot_level_groups(BOT_LEVEL_NAMES)
    comparisons = [
        {
            "baseline": baseline,
            "model": model,
            "levels": {
                label: pair_report(models[baseline], models[model], levels)
                for label, levels in groups
            },
        }
        for baseline, model in baseline_model_pairs(list(models), args.all_pairs)
    ]
    for label, _ in groups:
        for pair in comparisons:
            report = pair["levels"][label]
            if report is not None:
                print(f"== {label}")
                lines = report_lines(pair["baseline"], pair["model"], report)
                print("\n".join(lines) + "\n")
    print("* = range does not include 0 (not adjusted for multiple comparisons)")

    if args.out:
        save_json(
            {
                "confidence": 0.95,
                "interval": "paired setup bootstrap within levels, "
                f"{BOOTSTRAP_SAMPLES} samples",
                "comparisons": comparisons,
            },
            args.out,
        )
        print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
