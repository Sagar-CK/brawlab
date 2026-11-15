"""Win rates with 95% ranges (Wilson score intervals) for arena evaluations.

A win rate from N matches is only an estimate: 2 wins out of 10 is 20%, but the true
rate could be anywhere from about 6% to 51%. The Wilson score interval gives that
range. Unlike the plain "p +/- 1.96 * standard error" formula, it always stays inside
0-100% and stays reliable for small N and for win rates close to 0% or 100%.

Draws count as not-wins. Results are shown per bot level and pooled over all levels.

Usage:
    uv run python analysis/win_rate_ranges.py NAME=runs/arena/DIR [NAME=DIR1,DIR2,...]
        [--out win_rates.json]

Any number of models can be given; each gets its own column. A comma-separated list
of folders pools several evaluation schedules into one model's matches, as in
compare_r2.py. --out also saves the numbers as JSON.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

# One match result from an arena report.json (keys such as "level", "outcome").
ArenaMatch = dict[str, Any]
# All complete matches of one model, keyed by (schedule seed, bot level).
ModelMatches = dict[tuple[int, int], ArenaMatch]
# Win count, match count, win rate and range ends for one group of matches.
WinRateRange = dict[str, Any]
# Model name -> bot level group label -> its WinRateRange (None if no matches).
WinRatesByModel = dict[str, dict[str, WinRateRange | None]]

# Bot levels used in the evaluations since round 2, with their display names.
BOT_LEVEL_NAMES: dict[int, str] = {6: "Hard", 7: "Extreme", 8: "Chosen"}

# Label of the group that pools all bot levels.
ALL_LEVELS_LABEL = "All levels"

# z-score for a two-sided 95% interval.
Z_SCORE_95 = 1.959964

# Width of one model's column in the printed win-rate table.
MODEL_COLUMN_WIDTH = 26


def wilson_interval(
    wins: int, total: int, z_score: float = Z_SCORE_95
) -> tuple[float, float] | None:
    """Compute the Wilson score interval for a win rate.

    Args:
        wins: Number of matches won.
        total: Total number of matches played.
        z_score: z-score of the interval; the default gives a 95% interval.

    Returns:
        A (low, high) tuple of win rates between 0 and 1, or None when total is 0.

    Raises:
        ValueError: If wins is negative or larger than total.
    """
    if not 0 <= wins <= max(total, 0):
        raise ValueError(
            f"wins must be between 0 and total, got wins={wins}, total={total}"
        )
    if total == 0:
        return None

    win_rate = wins / total
    z_squared = z_score * z_score
    # The Wilson centre is pulled from the win rate towards 50%, more for small totals.
    denominator = 1 + z_squared / total
    center = (win_rate + z_squared / (2 * total)) / denominator
    half_width = (
        z_score
        * math.sqrt(win_rate * (1 - win_rate) / total + z_squared / (4 * total * total))
        / denominator
    )

    # Clamp tiny floating-point overshoots so the range stays inside [0, 1].
    return max(0.0, center - half_width), min(1.0, center + half_width)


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


def win_rate_range(matches: list[ArenaMatch]) -> WinRateRange | None:
    """Count the wins in some matches and compute the win rate with its 95% range.

    Args:
        matches: Match results, each with an "outcome" of "win", "loss" or "draw".

    Returns:
        A dict with "wins", "matches", "win_rate", "low" and "high" (rates between
        0 and 1), or None when there are no matches.
    """
    total = len(matches)
    if total == 0:
        return None

    wins = sum(match["outcome"] == "win" for match in matches)
    interval = wilson_interval(wins, total)
    assert interval is not None  # total > 0 here, so an interval always exists
    low, high = interval
    return {
        "wins": wins,
        "matches": total,
        "win_rate": wins / total,
        "low": low,
        "high": high,
    }


def format_win_rate_cell(result: WinRateRange | None) -> str:
    """Format one win rate and its range for the printed table.

    Args:
        result: The output of win_rate_range, or None when there were no matches.

    Returns:
        A string such as "23% [18-28%] (61/270)", or "-" when result is None.
    """
    if result is None:
        return "-"
    return (
        f"{result['win_rate']:.0%} [{result['low'] * 100:.0f}-{result['high']:.0%}]"
        f" ({result['wins']}/{result['matches']})"
    )


def win_rates_by_level(
    matches_by_model: dict[str, ModelMatches],
    level_names: dict[int, str] = BOT_LEVEL_NAMES,
) -> WinRatesByModel:
    """Compute the win rate and its range for every model and group of bot levels.

    Args:
        matches_by_model: Matches of each model, keyed by model name (in display
            order).
        level_names: Bot levels to report, mapping level number to its display name.

    Returns:
        A nested dict: model name -> level group label -> the output of
        win_rate_range (None for a group with no matches).
    """
    groups = bot_level_groups(level_names)
    return {
        model: {
            label: win_rate_range(
                [match for match in matches.values() if match["level"] in levels]
            )
            for label, levels in groups
        }
        for model, matches in matches_by_model.items()
    }


def win_rate_table_lines(win_rates: WinRatesByModel) -> list[str]:
    """Build the printed table: one row per group of bot levels, one column per model.

    Args:
        win_rates: The output of win_rates_by_level.

    Returns:
        The table's lines: a header, then one line per group of bot levels.
    """
    models = list(win_rates)
    # Every model has the same groups, in the same order, so take them from the first.
    labels = list(next(iter(win_rates.values()))) if win_rates else []

    lines = [f"{'':<12}" + "".join(f"{m:>{MODEL_COLUMN_WIDTH}}" for m in models)]
    for label in labels:
        cells = [format_win_rate_cell(win_rates[model][label]) for model in models]
        lines.append(
            f"{label:<12}" + "".join(f"{c:>{MODEL_COLUMN_WIDTH}}" for c in cells)
        )
    return lines


def save_win_rates_json(win_rates: WinRatesByModel, path: Path) -> None:
    """Save the win rates and ranges as JSON, for charts and tables in the report.

    Args:
        win_rates: The output of win_rates_by_level.
        path: The JSON file to write; its parent folders are created if needed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"confidence": 0.95, "interval": "wilson", "models": win_rates}
    path.write_text(json.dumps(payload, indent=2) + "\n")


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


def main() -> None:
    """Parse the command line, print the win-rate table and optionally save it."""
    parser = argparse.ArgumentParser(
        description="Win rates with 95%% ranges for arena evaluations."
    )
    parser.add_argument(
        "models",
        nargs="+",
        type=parse_model_argument,
        metavar="NAME=DIR[,DIR...]",
        help="a model's name and its arena folder(s); the first is listed first",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="also save the numbers to this JSON file",
    )
    args = parser.parse_args()

    matches_by_model = {
        model: load_arena_matches(folders) for model, folders in args.models
    }
    win_rates = win_rates_by_level(matches_by_model)
    print("Wins: rate [95% range] (wins/matches)")
    print("\n".join(win_rate_table_lines(win_rates)))

    if args.out:
        save_win_rates_json(win_rates, args.out)
        print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
