r"""Gaps between models on the same setups, with 95% bootstrap ranges.

Every model plays the same setups from both fighter slots. For each metric (match
points, net damage, stock margin) the gap is the mean per-game difference, model
minus baseline. Its 95% range comes from a paired bootstrap: setups are resampled
with replacement within each bot level, keeping both slots and both models together.
A gap is marked "*" when its range does not include 0. Points are printed as a total
over all games, so a +300 gap on 700 games means 300 more match points.

Testing many levels and metrics finds some gaps by luck alone. Each gap therefore
also gets a p-value from a paired sign-flip test (if the two models were equal,
swapping them within a setup would change nothing), and the p-values are adjusted
with Holm's method over one family per pair of models: every single bot level played
x every metric. Gaps marked "**" stay below 0.05 after this adjustment. The pooled
"All levels" group is not part of the family and is not adjusted. With --all-pairs,
each pair is its own family.

The ranges and p-values cover luck of the matchups only, not variation between training runs; see
multi_run_comparison.py. The models must have played exactly the same setups.

Usage:
    uv run --no-project --with numpy python analysis/paired_model_gaps.py \
        NAME=SOURCE[,SOURCE...] NAME=SOURCE [--all-pairs] [--out gaps.json]

A SOURCE is a per-game CSV, "FILE.csv@ARM" to pick one policy from a CSV that holds
several, or an arena folder with a report.json. The first model is the baseline that
the others are compared to; --all-pairs compares every pair instead. For the README's
headline comparisons:

    F=docs/figures
    uv run --no-project --with numpy python analysis/paired_model_gaps.py --all-pairs \
        imitation=$F/final-test-20261130/matches.csv@imitation \
        ppo2048=$F/final-test-20261130/matches.csv@ppo2048 \
        ppo4096=$F/reopened-bank/ppo4096-matches.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

# arena_eval_utils.py sits next to this file; running the script puts this folder
# on sys.path.
from arena_eval_utils import (
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    BOT_LEVEL_NAMES,
    PER_MATCH_METRICS,
    SIGNIFICANCE_LEVEL,
    ModelMatches,
    PairGapsByLevel,
    add_all_pairs_argument,
    add_models_argument,
    add_out_argument,
    baseline_model_pairs,
    bot_level_groups,
    common_setups,
    draw_setup_weights,
    gap_table_lines,
    load_matches_by_model,
    percentile_range,
    save_json,
    setup_values,
)

# Game and setup counts and one MetricGap per metric.
PairGaps = dict[str, Any]


def sign_flip_p_values(
    diffs: np.ndarray,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> np.ndarray:
    """Test paired differences against zero by randomly flipping setups' signs.

    If two models were equally good, swapping them within a setup would be as likely
    as not, so the sign of each setup's difference would be a fair coin flip. A
    setup's two fighter slots and all its metrics are flipped together. The p-value
    is the share of random flips with a mean at least as far from 0 as observed.

    Args:
        diffs: Per-setup differences, shape (metrics, setups).
        samples: Number of random flips.
        seed: Random seed, so the result is reproducible.

    Returns:
        One two-sided p-value per metric. Counting the observed result as one of the
        flips keeps every p-value above 0: the smallest is 1 / (samples + 1).
    """
    rng = np.random.default_rng(seed)
    signs = 2 * rng.integers(0, 2, size=(samples, diffs.shape[1]), dtype=np.int8) - 1
    flipped = np.abs(signs @ diffs.T)
    observed = np.abs(diffs.sum(axis=1))
    # Ties count as "at least as far"; the tolerance keeps floating-point noise from
    # breaking them.
    tolerance = 1e-9 * np.maximum(1.0, np.abs(diffs).sum(axis=1))
    at_least = (flipped >= observed - tolerance).sum(axis=0)
    return (at_least + 1) / (samples + 1)


def holm_adjust(p_values: list[float]) -> list[float]:
    """Adjust a family of p-values for multiple comparisons with Holm's method.

    Rejecting every adjusted value below 0.05 keeps the chance of even one false
    finding in the family below 5%, whether or not the tests are independent.

    Args:
        p_values: The family's unadjusted p-values.

    Returns:
        The adjusted p-values, in the same order, at most 1.
    """
    adjusted = [0.0] * len(p_values)
    largest = 0.0
    for rank, index in enumerate(
        sorted(range(len(p_values)), key=p_values.__getitem__)
    ):
        scaled = (len(p_values) - rank) * p_values[index]
        # A larger p-value must never get a smaller adjusted value.
        largest = max(largest, min(1.0, scaled))
        adjusted[index] = largest
    return adjusted


def add_holm_adjustment(levels: dict[str, PairGaps | None], labels: list[str]) -> None:
    """Add Holm-adjusted p-values to one pair's gaps, in place.

    Args:
        levels: Level group label -> the output of gaps_on_same_setups.
        labels: The single-level groups that form the family, with every metric.
    """
    family = [
        gaps[metric]
        for label in labels
        if (gaps := levels[label]) is not None
        for metric in PER_MATCH_METRICS
    ]
    for gap, p_holm in zip(
        family, holm_adjust([gap["p_value"] for gap in family]), strict=True
    ):
        gap["p_holm"] = p_holm
        gap["significant_holm"] = p_holm < SIGNIFICANCE_LEVEL
        gap["holm_family_size"] = len(family)


def gaps_on_same_setups(
    baseline_matches: ModelMatches,
    model_matches: ModelMatches,
    levels: list[int],
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> PairGaps | None:
    """Compare a model to a baseline at some bot levels.

    Args:
        baseline_matches: The baseline model's games.
        model_matches: The compared model's games.
        levels: Bot levels to include.
        samples: Number of bootstrap samples.
        seed: Random seed, so the result is reproducible.

    Returns:
        A dict with "games" (per model), "setups", and one entry per metric in
        PER_MATCH_METRICS holding the per-game "gap", "low", "high",
        "significant" (the range excludes 0) and unadjusted "p_value". None when neither model played these levels.
    """
    setups = common_setups([baseline_matches, model_matches], levels)
    if not setups:
        return None

    weights = draw_setup_weights(np.random.default_rng(seed), setups, samples)
    count = weights.shape[1]
    pair_gaps: PairGaps = {"games": 2 * count, "setups": count}
    all_diffs = np.array(
        [
            setup_values(model_matches, setups, metric)
            - setup_values(baseline_matches, setups, metric)
            for metric in PER_MATCH_METRICS
        ]
    )
    p_values = sign_flip_p_values(all_diffs, samples, seed)
    for metric, diffs, p_value in zip(
        PER_MATCH_METRICS, all_diffs, p_values, strict=True
    ):
        low, high = percentile_range(weights @ diffs)
        pair_gaps[metric] = {
            "gap": float(diffs.mean()),
            "low": low,
            "high": high,
            # A range that does not include 0 means the gap is unlikely to be luck.
            "significant": low > 0 or high < 0,
            "p_value": float(p_value),
        }
    return pair_gaps


def pair_gaps_by_level(
    matches_by_model: dict[str, ModelMatches],
    pairs: list[tuple[str, str]],
    level_names: dict[int, str] = BOT_LEVEL_NAMES,
    samples: int = BOOTSTRAP_SAMPLES,
) -> list[PairGapsByLevel]:
    """Compare every chosen pair of models, per group of bot levels.

    Args:
        matches_by_model: Matches of each model, keyed by model name.
        pairs: (baseline, model) pairs, from arena_eval_utils.baseline_model_pairs.
        level_names: Bot levels to report, mapping level number to its display name.
        samples: Number of bootstrap resamples for each range.

    Returns:
        One dict per pair, with "baseline", "model" and "levels": level group label
        -> the output of gaps_on_same_setups (None when neither played those levels),
        with Holm-adjusted p-values added to the single-level groups.
    """
    groups = bot_level_groups(level_names)
    all_pair_gaps: list[PairGapsByLevel] = []
    for baseline, model in pairs:
        level_gaps = {
            label: gaps_on_same_setups(
                matches_by_model[baseline], matches_by_model[model], levels, samples
            )
            for label, levels in groups
        }
        add_holm_adjustment(level_gaps, list(level_names.values()))
        all_pair_gaps.append(
            {"baseline": baseline, "model": model, "levels": level_gaps}
        )
    return all_pair_gaps


def save_gaps_json(all_pair_gaps: list[PairGapsByLevel], path: Path) -> None:
    """Save the gaps as JSON, for charts and tables in the report.

    Args:
        all_pair_gaps: The output of pair_gaps_by_level.
        path: The JSON file to write; its parent folders are created if needed.
    """
    payload = {
        "confidence": 0.95,
        "interval": f"paired setup bootstrap within levels, {BOOTSTRAP_SAMPLES} samples",
        "p_value": f"paired setup sign-flip test, {BOOTSTRAP_SAMPLES} flips",
        "adjustment": "Holm, per pair over single levels x metrics; pooled excluded",
        "comparisons": all_pair_gaps,
    }
    save_json(payload, path)


def main() -> None:
    """Parse the command line, print the gap table and optionally save it."""
    parser = argparse.ArgumentParser(
        description="Gaps between models on the same setups, with 95%% ranges."
    )
    add_models_argument(
        parser, "a model's name and its results; the first is the baseline"
    )
    add_all_pairs_argument(parser)
    add_out_argument(parser)
    args = parser.parse_args()
    if len(args.models) < 2:
        parser.error("give at least two models to compare")

    matches_by_model = load_matches_by_model(args.models)
    pairs = baseline_model_pairs(list(matches_by_model), args.all_pairs)
    all_pair_gaps = pair_gaps_by_level(matches_by_model, pairs)
    for label, _ in bot_level_groups(BOT_LEVEL_NAMES):
        if all(pair["levels"][label] is None for pair in all_pair_gaps):
            continue
        print(f"{label}: gap [95% range]")
        print("\n".join(gap_table_lines(all_pair_gaps, label)) + "\n")
    print("*  = range does not include 0 (not adjusted for multiple comparisons)")
    print("** = Holm-adjusted p < 0.05 (single levels only; see --out for p-values)")

    if args.out:
        save_gaps_json(all_pair_gaps, args.out)
        print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
