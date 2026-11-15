"""Gaps between models on the same arena matches, with 95% bootstrap ranges.

Every model plays the same schedule of matches, so two models are compared match by
match on the matches both played. For each metric (win rate, damage margin, lives
taken) the gap is the mean per-match difference, model minus baseline, with a 95%
range from a paired bootstrap (resample the shared matches with replacement, many
times). A gap is marked "*" when its range does not include 0, meaning the difference
is unlikely to be luck. The saved JSON also holds the exact McNemar test on wins
(matches where only one of the two models won) as a p-value.

Matches are loaded with win_rate_ranges.py, which this script reuses unchanged.

Usage:
    uv run python analysis/paired_model_gaps.py NAME=runs/arena/DIR [NAME=DIR,...]
        [--all-pairs] [--out gaps.json]

The first model is the baseline that the others are compared to; --all-pairs compares
every pair instead. A comma-separated list of folders pools several evaluation
schedules into one model's matches. --out also saves the numbers as JSON.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

# win_rate_ranges.py sits next to this file; running the script puts this folder
# on sys.path.
from win_rate_ranges import (
    ALL_LEVELS_LABEL,
    BOT_LEVEL_NAMES,
    ArenaMatch,
    ModelMatches,
    bot_level_groups,
    load_arena_matches,
    parse_model_argument,
)

# Gap, range ends and significance of one metric between two models.
MetricGap = dict[str, Any]
# Shared match count, win counts, McNemar p-value and one MetricGap per metric.
PairGaps = dict[str, Any]
# A (baseline, model) pair with its PairGaps for each group of bot levels.
PairGapsByLevel = dict[str, Any]

# Width of one metric's column in the printed gap table.
GAP_COLUMN_WIDTH = 24

# Resamples for the bootstrap ranges; 10,000 keeps the range ends stable to about
# 0.1 points of win rate.
BOOTSTRAP_SAMPLES = 10_000

# Fixed random seed, so the same reports always give the same ranges.
BOOTSTRAP_SEED = 0

# Per-match value of each compared metric, computed from one match result.
PER_MATCH_METRICS: dict[str, Callable[[ArenaMatch], float]] = {
    "win_rate": lambda match: float(match["outcome"] == "win"),
    "damage_margin": lambda match: float(match["damage_dealt"] - match["damage_taken"]),
    "lives_taken": lambda match: float(match["stocks_taken"]),
}

# Column titles of the printed gap table.
METRIC_COLUMN_TITLES: dict[str, str] = {
    "win_rate": "Win rate",
    "damage_margin": "Damage margin",
    "lives_taken": "Lives taken",
}

# How each metric is printed: (scale factor, decimal places, unit suffix).
# Win rate is shown in percentage points, the others in their own units.
METRIC_DISPLAY_FORMAT: dict[str, tuple[int, int, str]] = {
    "win_rate": (100, 0, " pts"),
    "damage_margin": (1, 0, ""),
    "lives_taken": (1, 2, ""),
}


def bootstrap_mean_range(
    per_match_diffs: np.ndarray,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """Compute a 95% range for the mean of per-match differences by bootstrapping.

    The shared matches are resampled with replacement `samples` times; the range is
    the middle 95% of the resampled means.

    Args:
        per_match_diffs: Per-match differences (model minus baseline), one per
            shared match.
        samples: Number of bootstrap resamples.
        seed: Random seed, so the result is reproducible.

    Returns:
        A (low, high) tuple: the 2.5th and 97.5th percentiles of the resampled means.

    Raises:
        ValueError: If per_match_diffs is empty.
    """
    if len(per_match_diffs) == 0:
        raise ValueError("need at least one match to bootstrap")

    rng = np.random.default_rng(seed)
    # Each row of `resample_indices` is one resample: match indices drawn with
    # replacement. Taking all resamples at once is much faster than a Python loop.
    resample_indices = rng.integers(
        0, len(per_match_diffs), size=(samples, len(per_match_diffs))
    )
    resample_means = per_match_diffs[resample_indices].mean(axis=1)
    low, high = np.percentile(resample_means, [2.5, 97.5])
    return float(low), float(high)


def mcnemar_exact_p_value(only_baseline_won: int, only_model_won: int) -> float:
    """Compute the exact two-sided McNemar p-value on paired wins.

    Only the matches where exactly one of the two models won carry information. If the
    models were equally good, each of those would be a fair coin flip, so the p-value
    is the chance of a split at least this uneven from fair coin flips.

    Args:
        only_baseline_won: Matches won by the baseline but not by the model.
        only_model_won: Matches won by the model but not by the baseline.

    Returns:
        The p-value, between 0 and 1. It is 1.0 when there are no such matches.
    """
    split_matches = only_baseline_won + only_model_won
    if split_matches == 0:
        return 1.0
    smaller_side = min(only_baseline_won, only_model_won)
    # Chance of `smaller_side` or fewer heads in fair flips, doubled for two sides.
    one_tail = (
        sum(math.comb(split_matches, k) for k in range(smaller_side + 1))
        / 2**split_matches
    )
    return min(1.0, 2 * one_tail)


def gaps_on_shared_matches(
    baseline_matches: ModelMatches,
    model_matches: ModelMatches,
    levels: list[int],
    samples: int = BOOTSTRAP_SAMPLES,
) -> PairGaps | None:
    """Compare a model to a baseline on the matches both played at some bot levels.

    Args:
        baseline_matches: The baseline model's matches.
        model_matches: The compared model's matches.
        levels: Bot levels to include.
        samples: Number of bootstrap resamples for each range.

    Returns:
        A dict with "matches" (number of shared matches), "only_baseline_won",
        "only_model_won", "mcnemar_p", and one entry per metric in PER_MATCH_METRICS
        holding "gap", "low", "high" and "significant". None when fewer than 2
        matches are shared, since no range can be computed.
    """
    # Sorting the shared keys keeps the bootstrap reproducible across runs.
    shared_keys = sorted(
        key
        for key in baseline_matches.keys() & model_matches.keys()
        if key[1] in levels
    )
    if len(shared_keys) < 2:
        return None

    pair_gaps: PairGaps = {"matches": len(shared_keys)}
    for metric, per_match_value in PER_MATCH_METRICS.items():
        per_match_diffs = np.array(
            [
                per_match_value(model_matches[key])
                - per_match_value(baseline_matches[key])
                for key in shared_keys
            ]
        )
        low, high = bootstrap_mean_range(per_match_diffs, samples)
        pair_gaps[metric] = {
            "gap": float(per_match_diffs.mean()),
            "low": low,
            "high": high,
            # A range that does not include 0 means the gap is unlikely to be luck.
            "significant": low > 0 or high < 0,
        }

    # Matches where only one of the two won, for the McNemar test.
    paired_wins = [
        (
            baseline_matches[key]["outcome"] == "win",
            model_matches[key]["outcome"] == "win",
        )
        for key in shared_keys
    ]
    only_baseline_won = sum(base and not model for base, model in paired_wins)
    only_model_won = sum(model and not base for base, model in paired_wins)
    pair_gaps["only_baseline_won"] = only_baseline_won
    pair_gaps["only_model_won"] = only_model_won
    pair_gaps["mcnemar_p"] = mcnemar_exact_p_value(only_baseline_won, only_model_won)
    return pair_gaps


def baseline_model_pairs(models: list[str], all_pairs: bool) -> list[tuple[str, str]]:
    """Choose which (baseline, model) pairs to compare.

    Args:
        models: Model names, in the order given on the command line.
        all_pairs: Compare every pair instead of only against the first model.

    Returns:
        (baseline, model) pairs. By default the first model is the baseline for all
        others; with all_pairs, each model is the baseline for every later one.
    """
    if all_pairs:
        return [
            (baseline, model)
            for index, baseline in enumerate(models)
            for model in models[index + 1 :]
        ]
    return [(models[0], model) for model in models[1:]]


def pair_gaps_by_level(
    matches_by_model: dict[str, ModelMatches],
    pairs: list[tuple[str, str]],
    level_names: dict[int, str] = BOT_LEVEL_NAMES,
    samples: int = BOOTSTRAP_SAMPLES,
) -> list[PairGapsByLevel]:
    """Compare every chosen pair of models, per group of bot levels.

    Args:
        matches_by_model: Matches of each model, keyed by model name.
        pairs: (baseline, model) pairs, from baseline_model_pairs.
        level_names: Bot levels to report, mapping level number to its display name.
        samples: Number of bootstrap resamples for each range.

    Returns:
        One dict per pair, with "baseline", "model" and "levels": level group label
        -> the output of gaps_on_shared_matches (None when too few matches are
        shared).
    """
    groups = bot_level_groups(level_names)
    return [
        {
            "baseline": baseline,
            "model": model,
            "levels": {
                label: gaps_on_shared_matches(
                    matches_by_model[baseline], matches_by_model[model], levels, samples
                )
                for label, levels in groups
            },
        }
        for baseline, model in pairs
    ]


def format_gap_cell(metric: str, metric_gap: MetricGap) -> str:
    """Format one metric's gap and range for the printed gap table.

    Args:
        metric: A key of PER_MATCH_METRICS.
        metric_gap: That metric's entry from gaps_on_shared_matches ("gap", "low",
            "high", "significant").

    Returns:
        A string such as "+4 pts [-1, +9]" for win rate, "+19 [-4, +42]" for
        damage margin or "+0.07 [-0.07, +0.21]" for lives taken, ending in "*"
        when the gap is significant.
    """
    scale, decimals, unit = METRIC_DISPLAY_FORMAT[metric]
    gap, low, high = (metric_gap[key] * scale for key in ("gap", "low", "high"))
    significance_mark = "*" if metric_gap["significant"] else " "
    return (
        f"{gap:+.{decimals}f}{unit} [{low:+.{decimals}f}, {high:+.{decimals}f}]"
        f"{significance_mark}"
    )


def gap_table_lines(
    all_pair_gaps: list[PairGapsByLevel], label: str = ALL_LEVELS_LABEL
) -> list[str]:
    """Build the printed gap table for one group of bot levels: one row per pair.

    Args:
        all_pair_gaps: The output of pair_gaps_by_level.
        label: The level group to show, for example "All levels" or "Hard".

    Returns:
        The table's lines: a header, then one line per pair.
    """
    row_names = [f"{p['model']} vs {p['baseline']}" for p in all_pair_gaps]
    name_width = max((len(name) for name in row_names), default=0) + 2

    header = f"{'':<{name_width}}" + "".join(
        f"{title:>{GAP_COLUMN_WIDTH}}" for title in METRIC_COLUMN_TITLES.values()
    )
    lines = [header]
    for row_name, pair in zip(row_names, all_pair_gaps, strict=True):
        pair_gaps = pair["levels"][label]
        if pair_gaps is None:
            lines.append(
                f"{row_name:<{name_width}}"
                + f"{'no shared matches':>{GAP_COLUMN_WIDTH}}"
            )
            continue
        cells = [
            format_gap_cell(metric, pair_gaps[metric]) for metric in PER_MATCH_METRICS
        ]
        lines.append(
            f"{row_name:<{name_width}}"
            + "".join(f"{cell:>{GAP_COLUMN_WIDTH}}" for cell in cells)
        )
    return lines


def save_gaps_json(all_pair_gaps: list[PairGapsByLevel], path: Path) -> None:
    """Save the gaps as JSON, for charts and tables in the report.

    Args:
        all_pair_gaps: The output of pair_gaps_by_level.
        path: The JSON file to write; its parent folders are created if needed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "confidence": 0.95,
        "interval": f"paired bootstrap, {BOOTSTRAP_SAMPLES} samples",
        "comparisons": all_pair_gaps,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    """Parse the command line, print the gap table and optionally save it."""
    parser = argparse.ArgumentParser(
        description="Gaps between models on the same matches, with 95%% ranges."
    )
    parser.add_argument(
        "models",
        nargs="+",
        type=parse_model_argument,
        metavar="NAME=DIR[,DIR...]",
        help="a model's name and its arena folder(s); the first is the baseline",
    )
    parser.add_argument(
        "--all-pairs",
        action="store_true",
        help="compare every pair of models, not only each one against the first",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="also save the numbers to this JSON file",
    )
    args = parser.parse_args()
    if len(args.models) < 2:
        parser.error("give at least two models to compare")

    matches_by_model = {
        model: load_arena_matches(folders) for model, folders in args.models
    }
    pairs = baseline_model_pairs(list(matches_by_model), args.all_pairs)
    all_pair_gaps = pair_gaps_by_level(matches_by_model, pairs)
    print(f"Gap on the same matches, {ALL_LEVELS_LABEL.lower()}: gap [95% range]")
    print("\n".join(gap_table_lines(all_pair_gaps)))
    print("* = real difference (range does not include 0)")

    if args.out:
        save_gaps_json(all_pair_gaps, args.out)
        print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
