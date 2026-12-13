"""Match points and win/draw/loss counts per model, with 95% bootstrap ranges.

A win earns one match point and a draw half. The 95% range of each total resamples
setups within bot levels, keeping both fighter slots together, because a setup's two
games are not independent. Results are shown per bot level and over all levels.

A range cannot see outcomes that never happened: a model that won every game gets a
zero-width range, which does not mean its true score is certain.

Usage:
    uv run --no-project --with numpy python analysis/win_rate_ranges.py
        NAME=SOURCE[,SOURCE...] [NAME=SOURCE ...] [--out points.json]

Any number of models can be given; each gets its own column. Sources are described in
paired_model_gaps.py. --out also saves the numbers as JSON.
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
    OUTCOME_POINTS,
    ModelMatches,
    add_models_argument,
    add_out_argument,
    bot_level_groups,
    draw_setup_weights,
    load_matches_by_model,
    percentile_range,
    save_json,
    setup_values,
    setups_by_level,
)

# Outcome counts, total points and range ends for one group of games.
PointsRange = dict[str, Any]
# Model name -> bot level group label -> its PointsRange (None if no games).
PointsByModel = dict[str, dict[str, PointsRange | None]]

# Width of one model's column in the printed table.
MODEL_COLUMN_WIDTH = 38


def points_range(
    matches: ModelMatches,
    levels: list[int],
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> PointsRange | None:
    """Count outcomes and total the match points, with a 95% range.

    Args:
        matches: One model's games.
        levels: Bot levels to include.
        samples: Number of bootstrap samples.
        seed: Random seed, so the result is reproducible.

    Returns:
        A dict with "games", "outcomes" (wins, draws, losses), "points", "low" and
        "high" (totals), or None when the model has no games at these levels.
    """
    setups = setups_by_level(matches, levels)
    if not setups:
        return None

    values = setup_values(matches, setups, "match_points")
    weights = draw_setup_weights(np.random.default_rng(seed), setups, samples)
    games = 2 * len(values)
    low, high = percentile_range(weights @ values * games)
    outcomes = [m["outcome"] for m in matches.values() if m["level"] in levels]
    return {
        "games": games,
        "outcomes": {outcome: outcomes.count(outcome) for outcome in OUTCOME_POINTS},
        "points": float(values.sum() * 2),
        "low": low,
        "high": high,
    }


def format_points_cell(result: PointsRange | None) -> str:
    """Format one points total and its range for the printed table.

    Args:
        result: The output of points_range, or None when there were no games.

    Returns:
        A string such as "668.0/700 [655.0-680.0] (663-10-27)", or "-" when result
        is None.
    """
    if result is None:
        return "-"
    record = "-".join(str(count) for count in result["outcomes"].values())
    return (
        f"{result['points']:.1f}/{result['games']}"
        f" [{result['low']:.1f}-{result['high']:.1f}] ({record})"
    )


def points_by_level(
    matches_by_model: dict[str, ModelMatches],
    level_names: dict[int, str] = BOT_LEVEL_NAMES,
    samples: int = BOOTSTRAP_SAMPLES,
) -> PointsByModel:
    """Compute the points and range for every model and group of bot levels.

    Args:
        matches_by_model: Games of each model, keyed by model name (in display order).
        level_names: Bot levels to report, mapping level number to its display name.
        samples: Number of bootstrap samples.

    Returns:
        A nested dict: model name -> level group label -> the output of points_range.
    """
    groups = bot_level_groups(level_names)
    return {
        model: {
            label: points_range(matches, levels, samples) for label, levels in groups
        }
        for model, matches in matches_by_model.items()
    }


def points_table_lines(points: PointsByModel) -> list[str]:
    """Build the printed table: one row per group of bot levels, one column per model.

    Args:
        points: The output of points_by_level.

    Returns:
        The table's lines: a header, then one line per group of bot levels.
    """
    models = list(points)
    # Every model has the same groups, in the same order, so take them from the first.
    labels = list(next(iter(points.values()))) if points else []

    lines = [f"{'':<12}" + "".join(f"{m:>{MODEL_COLUMN_WIDTH}}" for m in models)]
    for label in labels:
        cells = [format_points_cell(points[model][label]) for model in models]
        lines.append(
            f"{label:<12}" + "".join(f"{c:>{MODEL_COLUMN_WIDTH}}" for c in cells)
        )
    return lines


def save_points_json(points: PointsByModel, path: Path) -> None:
    """Save the points and ranges as JSON, for charts and tables in the report.

    Args:
        points: The output of points_by_level.
        path: The JSON file to write; its parent folders are created if needed.
    """
    save_json(
        {
            "confidence": 0.95,
            "interval": f"setup bootstrap within levels, {BOOTSTRAP_SAMPLES} samples",
            "models": points,
        },
        path,
    )


def main() -> None:
    """Parse the command line, print the points table and optionally save it."""
    parser = argparse.ArgumentParser(
        description="Match points with 95%% ranges for arena evaluations."
    )
    add_models_argument(
        parser, "a model's name and its results; the first is listed first"
    )
    add_out_argument(parser)
    args = parser.parse_args()

    matches_by_model = load_matches_by_model(args.models)
    points = points_by_level(matches_by_model)
    print("Match points/games [95% range] (wins-draws-losses)")
    print("\n".join(points_table_lines(points)))

    if args.out:
        save_points_json(points, args.out)
        print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
