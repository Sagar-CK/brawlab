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
import math
from pathlib import Path
from typing import Any

# arena_eval_utils.py sits next to this file; running the script puts this folder
# on sys.path.
from arena_eval_utils import (
    BOT_LEVEL_NAMES,
    Z_SCORE_95,
    ArenaMatch,
    ModelMatches,
    add_models_argument,
    add_out_argument,
    bot_level_groups,
    load_matches_by_model,
    save_json,
)

# Win count, match count, win rate and range ends for one group of matches.
WinRateRange = dict[str, Any]
# Model name -> bot level group label -> its WinRateRange (None if no matches).
WinRatesByModel = dict[str, dict[str, WinRateRange | None]]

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
    save_json({"confidence": 0.95, "interval": "wilson", "models": win_rates}, path)


def main() -> None:
    """Parse the command line, print the win-rate table and optionally save it."""
    parser = argparse.ArgumentParser(
        description="Win rates with 95%% ranges for arena evaluations."
    )
    add_models_argument(
        parser, "a model's name and its arena folder(s); the first is listed first"
    )
    add_out_argument(parser)
    args = parser.parse_args()

    matches_by_model = load_matches_by_model(args.models)
    win_rates = win_rates_by_level(matches_by_model)
    print("Wins: rate [95% range] (wins/matches)")
    print("\n".join(win_rate_table_lines(win_rates)))

    if args.out:
        save_win_rates_json(win_rates, args.out)
        print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
