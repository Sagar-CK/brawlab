"""Win rates with 95% ranges (Wilson score intervals) for arena evaluations.

A win rate from N matches is only an estimate: 2 wins out of 10 is 20%, but the true
rate could be anywhere from about 6% to 51%. The Wilson score interval gives that
range. Unlike the plain "p +/- 1.96 * standard error" formula, it always stays inside
0-100% and stays reliable for small N and for win rates close to 0% or 100%.

Draws count as not-wins. Results are shown per bot level and pooled over all levels.

Usage:
    uv run python analysis/stats.py NAME=runs/arena/DIR [NAME=DIR1,DIR2,...]
        [--out results.json]

Any number of models can be given; each gets its own column. A comma-separated list
of folders pools several evaluation schedules into one model's rows, as in
compare_r2.py. --out also saves the numbers as JSON.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

# One match result from an arena report.json (keys such as "level", "outcome").
MatchRow = dict[str, Any]
# Matches of one model, keyed by (schedule seed, bot level).
MatchTable = dict[tuple[int, int], MatchRow]

# Bot levels used in the evaluations since round 2.
LEVELS: dict[int, str] = {6: "Hard", 7: "Extreme", 8: "Chosen"}

# z-score for a two-sided 95% interval.
Z95 = 1.959964

# Width of one model's column in the printed table.
COLUMN_WIDTH = 26


def wilson(wins: int, n: int, z: float = Z95) -> tuple[float, float] | None:
    """Compute the Wilson score interval for a win rate.

    Args:
        wins: Number of matches won.
        n: Total number of matches played.
        z: z-score of the interval; the default gives a 95% interval.

    Returns:
        A (low, high) tuple of win rates between 0 and 1, or None when n is 0.

    Raises:
        ValueError: If wins is negative or larger than n.
    """
    if not 0 <= wins <= max(n, 0):
        raise ValueError(f"wins must be between 0 and n, got wins={wins}, n={n}")
    if n == 0:
        return None

    p = wins / n
    z2 = z * z
    # The Wilson centre is pulled from p towards 50%, more strongly for small n.
    denom = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half_width = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom

    # Clamp tiny floating-point overshoots so the range stays inside [0, 1].
    return max(0.0, center - half_width), min(1.0, center + half_width)


def load_matches(paths: str) -> MatchTable:
    """Load the complete matches of one model from one or more arena folders.

    Args:
        paths: One arena folder, or several separated by commas. Each folder must
            contain a report.json written by brawl_lab.state_arena.

    Returns:
        The model's complete matches keyed by (schedule seed, bot level). Matches
        with an error or without a result are skipped. If two folders contain the
        same key, the later folder's match is kept.
    """
    matches: MatchTable = {}
    for path in paths.split(","):
        report = json.loads((Path(path) / "report.json").read_text())
        for row in report["matches"]:
            # Crashed or unfinished matches have no reliable outcome.
            if "error" in row or not row.get("complete"):
                continue
            matches[(row["seed"], row["level"])] = row
    return matches


def level_groups(levels: dict[int, str]) -> list[tuple[str, list[int]]]:
    """List the groups of bot levels to report: each level alone, then all pooled.

    Args:
        levels: Bot levels, mapping level number to its display name.

    Returns:
        (label, level numbers) pairs, for example ("Hard", [6]) and
        ("All levels", [6, 7, 8]).
    """
    groups = [(label, [level]) for level, label in levels.items()]
    groups.append(("All levels", list(levels)))
    return groups


def win_stats(matches: list[MatchRow]) -> dict[str, float | int] | None:
    """Count the wins in some matches and compute the win rate with its 95% range.

    Args:
        matches: Match rows, each with an "outcome" of "win", "loss" or "draw".

    Returns:
        A dict with "wins", "matches", "win_rate", "low" and "high" (rates between
        0 and 1), or None when there are no matches.
    """
    n = len(matches)
    if n == 0:
        return None

    wins = sum(row["outcome"] == "win" for row in matches)
    interval = wilson(wins, n)
    assert interval is not None  # n > 0 here, so an interval always exists
    low, high = interval
    return {"wins": wins, "matches": n, "win_rate": wins / n, "low": low, "high": high}


def format_cell(result: dict[str, float | int] | None) -> str:
    """Format one result of win_stats for the printed table.

    Args:
        result: The output of win_stats, or None when there were no matches.

    Returns:
        A string such as "23% [18-28%] (61/270)", or "-" when result is None.
    """
    if result is None:
        return "-"
    return (
        f"{result['win_rate']:.0%} [{result['low'] * 100:.0f}-{result['high']:.0%}]"
        f" ({result['wins']}/{result['matches']})"
    )


def win_summary(
    data: dict[str, MatchTable], levels: dict[int, str] = LEVELS
) -> dict[str, dict[str, dict[str, float | int] | None]]:
    """Compute win stats for every model and every group of bot levels.

    Args:
        data: Matches of each model, keyed by model name (in display order).
        levels: Bot levels to report, mapping level number to its display name.

    Returns:
        A nested dict: model name -> level group label -> the output of win_stats
        (None for a group with no matches).
    """
    groups = level_groups(levels)
    return {
        name: {
            label: win_stats(
                [row for row in matches.values() if row["level"] in group_levels]
            )
            for label, group_levels in groups
        }
        for name, matches in data.items()
    }


def win_table(
    summary: dict[str, dict[str, dict[str, float | int] | None]],
) -> list[str]:
    """Build the win-rate table: one row per group of bot levels, one column per model.

    Args:
        summary: The output of win_summary.

    Returns:
        The table's lines: a header, then one line per group of bot levels.
    """
    names = list(summary)
    # Every model has the same groups, in the same order, so take them from the first.
    labels = list(next(iter(summary.values()))) if summary else []

    lines = [f"{'':<12}" + "".join(f"{name:>{COLUMN_WIDTH}}" for name in names)]
    for label in labels:
        cells = [format_cell(summary[name][label]) for name in names]
        lines.append(f"{label:<12}" + "".join(f"{c:>{COLUMN_WIDTH}}" for c in cells))
    return lines


def save_summary(
    summary: dict[str, dict[str, dict[str, float | int] | None]], path: Path
) -> None:
    """Save the win stats as JSON, for charts and tables in the report.

    Args:
        summary: The output of win_summary.
        path: The JSON file to write; its parent folders are created if needed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"confidence": 0.95, "interval": "wilson", "models": summary}
    path.write_text(json.dumps(payload, indent=2) + "\n")


def parse_model(spec: str) -> tuple[str, str]:
    """Split a NAME=DIR[,DIR...] command-line argument.

    Args:
        spec: The argument, for example "att05=runs/arena/att05".

    Returns:
        A (name, paths) tuple, where paths may hold several comma-separated folders.

    Raises:
        argparse.ArgumentTypeError: If the argument has no "=" or an empty part.
    """
    name, sep, paths = spec.partition("=")
    if not sep or not name or not paths:
        raise argparse.ArgumentTypeError(f"expected NAME=DIR[,DIR...], got {spec!r}")
    return name, paths


def main() -> None:
    """Parse the command line and print the win-rate table."""
    parser = argparse.ArgumentParser(
        description="Win rates with 95%% ranges for arena evaluations."
    )
    parser.add_argument(
        "models",
        nargs="+",
        type=parse_model,
        metavar="NAME=DIR[,DIR...]",
        help="a model's name and its arena folder(s); the first is listed first",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="also save the numbers to this JSON file",
    )
    args = parser.parse_args()

    data = {name: load_matches(paths) for name, paths in args.models}
    summary = win_summary(data)
    print("Wins: rate [95% range] (wins/matches)")
    print("\n".join(win_table(summary)))

    if args.out:
        save_summary(summary, args.out)
        print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
