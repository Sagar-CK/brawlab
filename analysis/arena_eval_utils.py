"""Shared helpers for the arena evaluation scripts in analysis/.

Used by win_rate_ranges.py, paired_model_gaps.py and power_analysis.py:
    - loading complete matches from arena report.json files (brawl_lab.state_arena),
    - the bot levels evaluated and how they are grouped in tables,
    - the NAME=DIR[,DIR...] model arguments and the --out option on the command line,
    - saving results as JSON,
    - the z-score of a two-sided 95% range.

This module has no command line of its own.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

# One match result from an arena report.json (keys such as "level", "outcome").
ArenaMatch = dict[str, Any]
# All complete matches of one model, keyed by (schedule seed, bot level).
ModelMatches = dict[tuple[int, int], ArenaMatch]

# Bot levels used in the evaluations since round 2, with their display names.
BOT_LEVEL_NAMES: dict[int, str] = {6: "Hard", 7: "Extreme", 8: "Chosen"}

# Label of the group that pools all bot levels.
ALL_LEVELS_LABEL = "All levels"

# z-score for a two-sided 95% range.
Z_SCORE_95 = 1.959964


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
