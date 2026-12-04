r"""Gaps between models on the same setups, with 95% bootstrap ranges.

Every model plays the same setups from both fighter slots. For each metric (match
points, net damage, stock margin) the gap is the mean per-game difference, model
minus baseline. Its 95% range comes from a paired bootstrap: setups are resampled
with replacement within each bot level, keeping both slots and both models together.
A gap is marked "*" when its range does not include 0. Points are printed as a total
over all games, so a +300 gap on 700 games means 300 more match points.

The ranges cover luck of the matchups only, not variation between training runs; see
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
        PER_MATCH_METRICS holding the per-game "gap", "low", "high" and
        "significant". None when neither model played these levels.
    """
    setups = common_setups([baseline_matches, model_matches], levels)
    if not setups:
        return None

    weights = draw_setup_weights(np.random.default_rng(seed), setups, samples)
    count = weights.shape[1]
    pair_gaps: PairGaps = {"games": 2 * count, "setups": count}
    for metric in PER_MATCH_METRICS:
        diffs = setup_values(model_matches, setups, metric) - setup_values(
            baseline_matches, setups, metric
        )
        low, high = percentile_range(weights @ diffs)
        pair_gaps[metric] = {
            "gap": float(diffs.mean()),
            "low": low,
            "high": high,
            # A range that does not include 0 means the gap is unlikely to be luck.
            "significant": low > 0 or high < 0,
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
        -> the output of gaps_on_same_setups (None when neither played those levels).
    """
    groups = bot_level_groups(level_names)
    return [
        {
            "baseline": baseline,
            "model": model,
            "levels": {
                label: gaps_on_same_setups(
                    matches_by_model[baseline], matches_by_model[model], levels, samples
                )
                for label, levels in groups
            },
        }
        for baseline, model in pairs
    ]


def save_gaps_json(all_pair_gaps: list[PairGapsByLevel], path: Path) -> None:
    """Save the gaps as JSON, for charts and tables in the report.

    Args:
        all_pair_gaps: The output of pair_gaps_by_level.
        path: The JSON file to write; its parent folders are created if needed.
    """
    payload = {
        "confidence": 0.95,
        "interval": f"paired setup bootstrap within levels, {BOOTSTRAP_SAMPLES} samples",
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
    print("* = real difference (range does not include 0)")

    if args.out:
        save_gaps_json(all_pair_gaps, args.out)
        print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
