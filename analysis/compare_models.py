"""Gaps between models on the same arena matches, with 95% ranges.

Every model plays the same schedule of matches, so two models are compared match by
match on the matches both played. For each metric (win rate, damage margin, lives
taken) the gap is the mean per-match difference, model minus baseline, with a 95%
range from a paired bootstrap (resample the shared matches with replacement, many
times). A gap is marked "*" when its range does not include 0, meaning the difference
is unlikely to be luck. The saved JSON also holds the exact McNemar test on wins
(matches where only one of the two models won) as a p-value.

Matches are loaded as in stats.py, which this script reuses without changing it.

Usage:
    uv run python analysis/compare_models.py NAME=runs/arena/DIR [NAME=DIR1,DIR2,...]
        [--all-pairs] [--out results.json]

The first model is the baseline that the others are compared to; --all-pairs compares
every pair instead. A comma-separated list of folders pools several evaluation
schedules into one model's rows. --out also saves the numbers as JSON.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

# stats.py sits next to this file; running the script puts this folder on sys.path.
from stats import LEVELS, MatchRow, MatchTable, level_groups, load_matches, parse_model

# Numbers for one comparison (counts, gaps, range ends), as saved to JSON.
Stats = dict[str, Any]

# Label of the group that pools all bot levels (as named by stats.level_groups).
ALL_LEVELS = "All levels"

# Width of one metric's column in the gap table.
GAP_WIDTH = 24

# Resamples for the bootstrap ranges; 10,000 keeps the range ends stable to about
# 0.1 points of win rate.
BOOTSTRAP_SAMPLES = 10_000

# Fixed random seed, so the same reports always give the same ranges.
BOOTSTRAP_SEED = 0

# Per-match value of each compared metric, computed from one match row.
METRICS: dict[str, Callable[[MatchRow], float]] = {
    "win_rate": lambda row: float(row["outcome"] == "win"),
    "damage_margin": lambda row: float(row["damage_dealt"] - row["damage_taken"]),
    "lives_taken": lambda row: float(row["stocks_taken"]),
}

# Column titles of the gap table.
METRIC_TITLES: dict[str, str] = {
    "win_rate": "Win rate",
    "damage_margin": "Damage margin",
    "lives_taken": "Lives taken",
}


def bootstrap_range(
    diffs: np.ndarray,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """Compute a 95% range for the mean of per-match differences by bootstrapping.

    The shared matches are resampled with replacement `samples` times; the range is
    the middle 95% of the resampled means.

    Args:
        diffs: Per-match differences (model minus baseline), one per shared match.
        samples: Number of bootstrap resamples.
        seed: Random seed, so the result is reproducible.

    Returns:
        A (low, high) tuple: the 2.5th and 97.5th percentiles of the resampled means.

    Raises:
        ValueError: If diffs is empty.
    """
    if len(diffs) == 0:
        raise ValueError("need at least one match to bootstrap")

    rng = np.random.default_rng(seed)
    # Each row of `picks` is one resample: len(diffs) match indices drawn with
    # replacement. Taking all resamples at once is much faster than a Python loop.
    picks = rng.integers(0, len(diffs), size=(samples, len(diffs)))
    means = diffs[picks].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def mcnemar_p(only_baseline: int, only_model: int) -> float:
    """Compute the exact two-sided McNemar p-value on paired wins.

    Only the matches where exactly one of the two models won carry information. If the
    models were equally good, each of those would be a fair coin flip, so the p-value
    is the chance of a split at least this uneven from fair coin flips.

    Args:
        only_baseline: Matches won by the baseline but not by the model.
        only_model: Matches won by the model but not by the baseline.

    Returns:
        The p-value, between 0 and 1. It is 1.0 when there are no such matches.
    """
    n = only_baseline + only_model
    if n == 0:
        return 1.0
    smaller = min(only_baseline, only_model)
    # Chance of `smaller` or fewer heads in n fair flips, doubled for two sides.
    tail = sum(math.comb(n, k) for k in range(smaller + 1)) / 2**n
    return min(1.0, 2 * tail)


def compare(
    baseline: MatchTable,
    model: MatchTable,
    group_levels: list[int],
    samples: int = BOOTSTRAP_SAMPLES,
) -> Stats | None:
    """Compare a model to a baseline on the matches both played at some bot levels.

    Args:
        baseline: The baseline model's matches.
        model: The compared model's matches.
        group_levels: Bot levels to include.
        samples: Number of bootstrap resamples for each range.

    Returns:
        A dict with "matches" (number of shared matches), "only_baseline_won",
        "only_model_won", "mcnemar_p", and one entry per metric in METRICS holding
        "gap", "low", "high" and "significant". None when fewer than 2 matches are
        shared, since no range can be computed.
    """
    # Sorting the shared keys keeps the bootstrap reproducible across runs.
    shared = sorted(
        key for key in baseline.keys() & model.keys() if key[1] in group_levels
    )
    if len(shared) < 2:
        return None

    result: Stats = {"matches": len(shared)}
    for metric, value in METRICS.items():
        diffs = np.array([value(model[k]) - value(baseline[k]) for k in shared])
        low, high = bootstrap_range(diffs, samples)
        result[metric] = {
            "gap": float(diffs.mean()),
            "low": low,
            "high": high,
            # A range that does not include 0 means the gap is unlikely to be luck.
            "significant": low > 0 or high < 0,
        }

    # Matches where only one of the two won, for the McNemar test.
    base_won = [baseline[k]["outcome"] == "win" for k in shared]
    model_won = [model[k]["outcome"] == "win" for k in shared]
    pairs = list(zip(base_won, model_won, strict=True))
    only_baseline = sum(b and not m for b, m in pairs)
    only_model = sum(m and not b for b, m in pairs)
    result["only_baseline_won"] = only_baseline
    result["only_model_won"] = only_model
    result["mcnemar_p"] = mcnemar_p(only_baseline, only_model)
    return result


def comparison_pairs(names: list[str], all_pairs: bool) -> list[tuple[str, str]]:
    """Choose which (baseline, model) pairs to compare.

    Args:
        names: Model names, in the order given on the command line.
        all_pairs: Compare every pair instead of only against the first model.

    Returns:
        (baseline, model) pairs. By default the first model is the baseline for all
        others; with all_pairs, each model is the baseline for every later one.
    """
    if all_pairs:
        return [(a, b) for i, a in enumerate(names) for b in names[i + 1 :]]
    return [(names[0], other) for other in names[1:]]


def gap_summary(
    data: dict[str, MatchTable],
    pairs: list[tuple[str, str]],
    levels: dict[int, str] = LEVELS,
    samples: int = BOOTSTRAP_SAMPLES,
) -> list[Stats]:
    """Compare every chosen pair of models, per group of bot levels.

    Args:
        data: Matches of each model, keyed by model name.
        pairs: (baseline, model) pairs, from comparison_pairs.
        levels: Bot levels to report, mapping level number to its display name.
        samples: Number of bootstrap resamples for each range.

    Returns:
        One dict per pair, with "baseline", "model" and "levels": level group label
        -> the output of compare (None when too few matches are shared).
    """
    groups = level_groups(levels)
    return [
        {
            "baseline": base,
            "model": name,
            "levels": {
                label: compare(data[base], data[name], group_levels, samples)
                for label, group_levels in groups
            },
        }
        for base, name in pairs
    ]


def format_gap(metric: str, stats: Stats) -> str:
    """Format one metric's gap and range for the gap table.

    Args:
        metric: A key of METRICS.
        stats: That metric's entry from compare ("gap", "low", "high",
            "significant").

    Returns:
        A string such as "+4 pts [-1, +9]" for win rate, "+19 [-4, +42]" for
        damage margin or "+0.07 [-0.07, +0.21]" for lives taken, ending in "*"
        when the gap is significant.
    """
    # Win rate is shown in percentage points, the others in their own units.
    scale, digits, unit = {
        "win_rate": (100, 0, " pts"),
        "damage_margin": (1, 0, ""),
        "lives_taken": (1, 2, ""),
    }[metric]
    gap, low, high = (stats[key] * scale for key in ("gap", "low", "high"))
    mark = "*" if stats["significant"] else " "
    return f"{gap:+.{digits}f}{unit} [{low:+.{digits}f}, {high:+.{digits}f}]{mark}"


def gap_table(comparisons: list[Stats], label: str = ALL_LEVELS) -> list[str]:
    """Build the gap table for one group of bot levels: one row per compared pair.

    Args:
        comparisons: The output of gap_summary.
        label: The level group to show, for example "All levels" or "Hard".

    Returns:
        The table's lines: a header, then one line per pair.
    """
    pair_names = [f"{c['model']} vs {c['baseline']}" for c in comparisons]
    first = max((len(name) for name in pair_names), default=0) + 2

    header = f"{'':<{first}}" + "".join(
        f"{title:>{GAP_WIDTH}}" for title in METRIC_TITLES.values()
    )
    lines = [header]
    for name, comparison in zip(pair_names, comparisons, strict=True):
        result = comparison["levels"][label]
        if result is None:
            lines.append(f"{name:<{first}}" + f"{'no shared matches':>{GAP_WIDTH}}")
            continue
        cells = [format_gap(metric, result[metric]) for metric in METRICS]
        lines.append(f"{name:<{first}}" + "".join(f"{c:>{GAP_WIDTH}}" for c in cells))
    return lines


def save_comparisons(comparisons: list[Stats], path: Path) -> None:
    """Save the gaps as JSON, for charts and tables in the report.

    Args:
        comparisons: The output of gap_summary.
        path: The JSON file to write; its parent folders are created if needed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "confidence": 0.95,
        "interval": f"paired bootstrap, {BOOTSTRAP_SAMPLES} samples",
        "comparisons": comparisons,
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
        type=parse_model,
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

    data = {name: load_matches(paths) for name, paths in args.models}
    comparisons = gap_summary(data, comparison_pairs(list(data), args.all_pairs))
    print(f"Gap on the same matches, {ALL_LEVELS.lower()}: gap [95% range]")
    print("\n".join(gap_table(comparisons)))
    print("* = real difference (range does not include 0)")

    if args.out:
        save_comparisons(comparisons, args.out)
        print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
