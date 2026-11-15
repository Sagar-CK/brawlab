"""Shared helpers for the arena evaluation scripts in analysis/.

Used by win_rate_ranges.py, paired_model_gaps.py, power_analysis.py and
multi_run_comparison.py:
    - loading complete matches from arena report.json files (brawl_lab.state_arena),
    - the bot levels evaluated and how they are grouped in tables,
    - the per-match metrics compared between models, and the printed gap table,
    - which (baseline, model) pairs to compare,
    - bootstrap settings and the z-score of a two-sided 95% range,
    - the NAME=DIR[,DIR...] model arguments, --all-pairs and --out options,
    - saving results as JSON.

This module has no command line of its own.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

# One match result from an arena report.json (keys such as "level", "outcome").
ArenaMatch = dict[str, Any]
# All complete matches of one model, keyed by (schedule seed, bot level).
ModelMatches = dict[tuple[int, int], ArenaMatch]
# Gap, range ends and significance of one metric between two models.
MetricGap = dict[str, Any]
# A (baseline, model) pair with its gaps (a MetricGap per metric) per bot level group.
PairGapsByLevel = dict[str, Any]

# Bot levels used in the evaluations since round 2, with their display names.
BOT_LEVEL_NAMES: dict[int, str] = {6: "Hard", 7: "Extreme", 8: "Chosen"}

# Label of the group that pools all bot levels.
ALL_LEVELS_LABEL = "All levels"

# z-score for a two-sided 95% range.
Z_SCORE_95 = 1.959964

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


def load_arena_matches(folders: str) -> ModelMatches:
    """Load the complete matches of one model from one or more arena folders.

    Args:
        folders: One arena folder, or several separated by commas. Each folder must
            contain a report.json written by brawl_lab.state_arena.

    Returns:
        The model's complete matches keyed by (schedule seed, bot level). Matches
        with an error or without a result are skipped. If two folders contain the
        same key, the later folder's match is kept.
    """
    matches: ModelMatches = {}
    for folder in folders.split(","):
        report = json.loads((Path(folder) / "report.json").read_text())
        for match in report["matches"]:
            # Crashed or unfinished matches have no reliable outcome.
            if "error" in match or not match.get("complete"):
                continue
            matches[(match["seed"], match["level"])] = match
    return matches


def load_matches_by_model(
    model_arguments: list[tuple[str, str]],
) -> dict[str, ModelMatches]:
    """Load every model's matches from parsed NAME=DIR[,DIR...] arguments.

    Args:
        model_arguments: (model name, folders) tuples, as parse_model_argument
            returns them, in display order.

    Returns:
        Each model's complete matches, keyed by model name in the same order.
    """
    return {model: load_arena_matches(folders) for model, folders in model_arguments}


def bot_level_groups(
    level_names: dict[int, str],
) -> list[tuple[str, list[int]]]:
    """List the groups of bot levels to report: each level alone, then all pooled.

    Args:
        level_names: Bot levels, mapping level number to its display name.

    Returns:
        (label, level numbers) pairs, for example ("Hard", [6]) and
        ("All levels", [6, 7, 8]).
    """
    groups = [(name, [level]) for level, name in level_names.items()]
    groups.append((ALL_LEVELS_LABEL, list(level_names)))
    return groups


def parse_model_argument(argument: str) -> tuple[str, str]:
    """Split a NAME=DIR[,DIR...] command-line argument.

    Args:
        argument: The argument, for example "att05=runs/arena/att05".

    Returns:
        A (model name, folders) tuple, where folders may hold several
        comma-separated arena folders.

    Raises:
        argparse.ArgumentTypeError: If the argument has no "=" or an empty part.
    """
    model, separator, folders = argument.partition("=")
    if not separator or not model or not folders:
        raise argparse.ArgumentTypeError(
            f"expected NAME=DIR[,DIR...], got {argument!r}"
        )
    return model, folders


def add_models_argument(parser: argparse.ArgumentParser, help_text: str) -> None:
    """Add the positional NAME=DIR[,DIR...] model arguments to a parser.

    Args:
        parser: The script's argument parser.
        help_text: What the models mean for this script, shown in --help.
    """
    parser.add_argument(
        "models",
        nargs="+",
        type=parse_model_argument,
        metavar="NAME=DIR[,DIR...]",
        help=help_text,
    )


def add_out_argument(parser: argparse.ArgumentParser) -> None:
    """Add the optional --out JSON file argument to a parser.

    Args:
        parser: The script's argument parser.
    """
    parser.add_argument(
        "--out",
        type=Path,
        help="also save the numbers to this JSON file",
    )


def save_json(payload: dict[str, Any], path: Path) -> None:
    """Save results as indented JSON, creating parent folders if needed.

    Args:
        payload: The results to save; must be JSON-serialisable.
        path: The JSON file to write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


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


def format_gap_cell(metric: str, metric_gap: MetricGap) -> str:
    """Format one metric's gap and range for the printed gap table.

    Args:
        metric: A key of PER_MATCH_METRICS.
        metric_gap: That metric's "gap", "low", "high" and "significant".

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
        all_pair_gaps: One dict per pair with "baseline", "model" and "levels"
            (level group label -> one MetricGap per metric, or None), as
            paired_model_gaps.pair_gaps_by_level and multi_run_comparison return.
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


def add_all_pairs_argument(parser: argparse.ArgumentParser) -> None:
    """Add the optional --all-pairs flag to a parser.

    Args:
        parser: The script's argument parser.
    """
    parser.add_argument(
        "--all-pairs",
        action="store_true",
        help="compare every pair of models, not only each one against the first",
    )
