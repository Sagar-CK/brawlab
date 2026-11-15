"""Power analysis for paired arena evaluations: how many matches prove a win-rate gap.

The question: if a new model truly wins `gap` more often than the baseline, how many
shared matches must both play so the gap's 95% range clears 0 (as marked "*" by
paired_model_gaps.py) in most experiments? And the reverse: with a fixed number of
matches, what is the smallest gap that can be proven?

Method (simulation, no game data needed):
    1. Assume true win rates: baseline p, model p + gap.
    2. Fake one experiment of N shared matches. Both models play the same matches,
       so their results are linked (a hard match is hard for both); `correlation`
       sets how strongly. Each match is one of: both win, only baseline wins, only
       model wins, neither.
    3. Compute the mean per-match gap and its 95% range, mean +/- 1.96 standard
       errors (close to the bootstrap range of paired_model_gaps.py for N >= 100).
    4. Repeat many times; the share of experiments whose range is fully above 0 is
       the "power". The target is usually 80%.

The default correlation, 0.25, is estimated from the round 16 comparison: a paired
standard error of 0.03 on wins over 270 matches at win rates near 19-23%.

Usage:
    uv run python analysis/power_analysis.py [--baseline-win-rate 0.19]
        [--gaps 3 5 8 10] [--matches 90 270 900] [--power 0.8]
        [--correlation 0.25] [--simulations 4000] [--out power.json]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

# Win rate of the current baseline against Hard and above (att05, round 16).
DEFAULT_BASELINE_WIN_RATE = 0.19

# Correlation between two models' wins on the same match; see the module docstring.
DEFAULT_CORRELATION = 0.25

# Share of experiments that must prove the gap; 80% is the usual standard.
DEFAULT_TARGET_POWER = 0.8

# Fake experiments per estimate. 4,000 gives a power estimate within about +/-1.3
# points (95%) near 80%.
DEFAULT_SIMULATIONS = 4_000

# Fixed random seed, so the same settings always give the same answers.
SIMULATION_SEED = 0

# z-score for a two-sided 95% range.
Z_SCORE_95 = 1.959964

# Largest match count the search tries before giving up.
MAX_MATCHES = 100_000

# Gaps (in win-rate points) and match counts shown when none are given.
DEFAULT_GAPS_IN_POINTS = [3.0, 5.0, 8.0, 10.0, 15.0]
DEFAULT_MATCH_COUNTS = [90, 270, 540, 900]

# The smallest detectable gap is searched to this precision, in win rate.
GAP_SEARCH_PRECISION = 0.001


def joint_win_probabilities(
    baseline_win_rate: float, model_win_rate: float, correlation: float
) -> np.ndarray:
    """Compute the chance of each joint result of one shared match.

    Args:
        baseline_win_rate: Chance the baseline wins a match, between 0 and 1.
        model_win_rate: Chance the model wins a match, between 0 and 1.
        correlation: Correlation between the two models' wins on the same match,
            between -1 and 1.

    Returns:
        Probabilities of [both win, only baseline wins, only model wins, neither],
        summing to 1.

    Raises:
        ValueError: If a win rate is outside [0, 1], or the correlation is not
            possible for these win rates.
    """
    for name, rate in (("baseline", baseline_win_rate), ("model", model_win_rate)):
        if not 0.0 <= rate <= 1.0:
            raise ValueError(f"{name} win rate must be in [0, 1], got {rate}")

    spread = math.sqrt(
        baseline_win_rate
        * (1 - baseline_win_rate)
        * model_win_rate
        * (1 - model_win_rate)
    )
    # P(both win) = P(A) P(B) + correlation * sd(A) sd(B), for 0/1 outcomes.
    both_win = baseline_win_rate * model_win_rate + correlation * spread
    only_baseline = baseline_win_rate - both_win
    only_model = model_win_rate - both_win
    neither = 1.0 - both_win - only_baseline - only_model

    probabilities = np.array([both_win, only_baseline, only_model, neither])
    # A small negative value means the correlation is too strong for these rates.
    if (probabilities < -1e-12).any():
        raise ValueError(
            f"correlation {correlation} is not possible for win rates "
            f"{baseline_win_rate} and {model_win_rate}"
        )
    return np.clip(probabilities, 0.0, 1.0)


def detection_rate(
    baseline_win_rate: float,
    gap: float,
    matches: int,
    correlation: float = DEFAULT_CORRELATION,
    simulations: int = DEFAULT_SIMULATIONS,
    seed: int = SIMULATION_SEED,
) -> float:
    """Estimate how often an experiment proves a true win-rate gap (the power).

    Args:
        baseline_win_rate: The baseline's true win rate, between 0 and 1.
        gap: How much higher the model's true win rate is, in win rate (0.05 is
            5 points).
        matches: Number of shared matches both models play.
        correlation: Correlation between the two models' wins on the same match.
        simulations: Number of fake experiments.
        seed: Random seed, so the result is reproducible.

    Returns:
        The share of fake experiments whose 95% range for the gap is fully above 0,
        between 0 and 1.

    Raises:
        ValueError: If matches is below 2, or the win rates or correlation are not
            possible.
    """
    if matches < 2:
        raise ValueError(f"need at least 2 matches, got {matches}")
    probabilities = joint_win_probabilities(
        baseline_win_rate, baseline_win_rate + gap, correlation
    )

    rng = np.random.default_rng(seed)
    # One row per fake experiment: how many matches had each joint result.
    counts = rng.multinomial(matches, probabilities, size=simulations)
    only_baseline_won = counts[:, 1]
    only_model_won = counts[:, 2]

    # Per match the gap is +1 (only model won), -1 (only baseline won) or 0.
    mean_gap = (only_model_won - only_baseline_won) / matches
    mean_square = (only_model_won + only_baseline_won) / matches
    # Sample variance of the per-match gaps, with the n - 1 correction.
    variance = (mean_square - mean_gap**2) * matches / (matches - 1)
    standard_error = np.sqrt(np.maximum(variance, 0.0) / matches)

    low = mean_gap - Z_SCORE_95 * standard_error
    return float((low > 0).mean())


def matches_needed(
    baseline_win_rate: float,
    gap: float,
    target_power: float = DEFAULT_TARGET_POWER,
    correlation: float = DEFAULT_CORRELATION,
    simulations: int = DEFAULT_SIMULATIONS,
    max_matches: int = MAX_MATCHES,
) -> int | None:
    """Find the fewest shared matches that prove a gap with the target power.

    Doubles the match count until the power is reached, then narrows down between
    the last two counts by bisection, to within about 2%.

    Args:
        baseline_win_rate: The baseline's true win rate, between 0 and 1.
        gap: How much higher the model's true win rate is, in win rate; must be
            above 0.
        target_power: Share of experiments that must prove the gap, for example 0.8.
        correlation: Correlation between the two models' wins on the same match.
        simulations: Number of fake experiments per estimate.
        max_matches: Largest match count to try.

    Returns:
        The number of matches per model, or None if even max_matches is not enough.

    Raises:
        ValueError: If gap is not above 0 or target_power is not in (0, 1).
    """
    if gap <= 0:
        raise ValueError(f"gap must be above 0, got {gap}")
    if not 0.0 < target_power < 1.0:
        raise ValueError(f"target power must be in (0, 1), got {target_power}")

    def is_enough(matches: int) -> bool:
        """Whether this many matches reach the target power."""
        power = detection_rate(
            baseline_win_rate, gap, matches, correlation, simulations
        )
        return power >= target_power

    # Double until enough: the answer then lies between too_few and enough.
    too_few, enough = 1, 2
    while not is_enough(enough):
        if enough >= max_matches:
            return None
        too_few, enough = enough, min(enough * 2, max_matches)

    # Bisect until the bracket is within about 2% of the answer.
    while enough - too_few > max(1, enough // 50):
        middle = (too_few + enough) // 2
        if is_enough(middle):
            enough = middle
        else:
            too_few = middle
    return enough


def smallest_detectable_gap(
    baseline_win_rate: float,
    matches: int,
    target_power: float = DEFAULT_TARGET_POWER,
    correlation: float = DEFAULT_CORRELATION,
    simulations: int = DEFAULT_SIMULATIONS,
) -> float | None:
    """Find the smallest true gap that a fixed number of matches proves.

    Args:
        baseline_win_rate: The baseline's true win rate, between 0 and 1.
        matches: Number of shared matches both models play.
        target_power: Share of experiments that must prove the gap, for example 0.8.
        correlation: Correlation between the two models' wins on the same match.
        simulations: Number of fake experiments per estimate.

    Returns:
        The smallest gap in win rate (0.08 is 8 points), to within
        GAP_SEARCH_PRECISION, or None if even a model that always wins is not
        proven.

    Raises:
        ValueError: If target_power is not in (0, 1).
    """
    if not 0.0 < target_power < 1.0:
        raise ValueError(f"target power must be in (0, 1), got {target_power}")

    def is_detected(gap: float) -> bool:
        """Whether a true gap of this size reaches the target power."""
        try:
            power = detection_rate(
                baseline_win_rate, gap, matches, correlation, simulations
            )
        except ValueError:
            # The correlation is not possible at this gap; treat it as not proven.
            return False
        return power >= target_power

    largest_gap = 1.0 - baseline_win_rate  # the model wins every match
    if not is_detected(largest_gap):
        return None

    # Bisect between a gap that is not proven (0) and one that is.
    not_detected, detected = 0.0, largest_gap
    while detected - not_detected > GAP_SEARCH_PRECISION:
        middle = (not_detected + detected) / 2
        if is_detected(middle):
            detected = middle
        else:
            not_detected = middle
    return detected


def power_tables(
    baseline_win_rate: float,
    gaps: list[float],
    match_counts: list[int],
    target_power: float = DEFAULT_TARGET_POWER,
    correlation: float = DEFAULT_CORRELATION,
    simulations: int = DEFAULT_SIMULATIONS,
) -> dict[str, Any]:
    """Answer both questions for several gaps and match counts.

    Args:
        baseline_win_rate: The baseline's true win rate, between 0 and 1.
        gaps: Gaps in win rate to find the needed matches for.
        match_counts: Match counts to find the smallest detectable gap for.
        target_power: Share of experiments that must prove the gap.
        correlation: Correlation between the two models' wins on the same match.
        simulations: Number of fake experiments per estimate.

    Returns:
        A dict with the settings, "matches_needed" (a list of {"gap", "matches"})
        and "smallest_detectable_gap" (a list of {"matches", "gap"}). A None value
        means the answer is out of reach.
    """
    return {
        "baseline_win_rate": baseline_win_rate,
        "target_power": target_power,
        "correlation": correlation,
        "simulations": simulations,
        "matches_needed": [
            {
                "gap": gap,
                "matches": matches_needed(
                    baseline_win_rate, gap, target_power, correlation, simulations
                ),
            }
            for gap in gaps
        ],
        "smallest_detectable_gap": [
            {
                "matches": matches,
                "gap": smallest_detectable_gap(
                    baseline_win_rate, matches, target_power, correlation, simulations
                ),
            }
            for matches in match_counts
        ],
    }


def power_table_lines(tables: dict[str, Any]) -> list[str]:
    """Format the output of power_tables as two printed tables.

    Args:
        tables: The output of power_tables.

    Returns:
        The lines of both tables, with a title line each.
    """
    settings = (
        f"baseline wins {tables['baseline_win_rate']:.0%}, "
        f"correlation {tables['correlation']:.2f}"
    )
    power = f"{tables['target_power']:.0%}"

    lines = [f"Matches needed to prove a gap {power} of the time ({settings})"]
    lines.append(f"{'Gap':>10}{'Matches':>12}")
    for row in tables["matches_needed"]:
        matches = "out of reach" if row["matches"] is None else f"{row['matches']:,}"
        lines.append(f"{row['gap'] * 100:>+6.1f} pts{matches:>12}")

    lines.append("")
    lines.append(f"Smallest gap proven {power} of the time ({settings})")
    lines.append(f"{'Matches':>10}{'Gap':>12}")
    for row in tables["smallest_detectable_gap"]:
        gap = "out of reach" if row["gap"] is None else f"+{row['gap'] * 100:.1f} pts"
        lines.append(f"{row['matches']:>10,}{gap:>12}")
    return lines


def main() -> None:
    """Parse the command line, print both power tables and optionally save them."""
    parser = argparse.ArgumentParser(
        description="How many shared arena matches prove a win-rate gap."
    )
    parser.add_argument(
        "--baseline-win-rate",
        type=float,
        default=DEFAULT_BASELINE_WIN_RATE,
        help="the baseline's true win rate, between 0 and 1 (default: %(default)s)",
    )
    parser.add_argument(
        "--gaps",
        type=float,
        nargs="+",
        default=DEFAULT_GAPS_IN_POINTS,
        help="gaps in win-rate points to find the needed matches for",
    )
    parser.add_argument(
        "--matches",
        type=int,
        nargs="+",
        default=DEFAULT_MATCH_COUNTS,
        help="match counts to find the smallest provable gap for",
    )
    parser.add_argument(
        "--power",
        type=float,
        default=DEFAULT_TARGET_POWER,
        help="share of experiments that must prove the gap (default: %(default)s)",
    )
    parser.add_argument(
        "--correlation",
        type=float,
        default=DEFAULT_CORRELATION,
        help="correlation of two models' wins on a match (default: %(default)s)",
    )
    parser.add_argument(
        "--simulations",
        type=int,
        default=DEFAULT_SIMULATIONS,
        help="fake experiments per estimate (default: %(default)s)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="also save the numbers to this JSON file",
    )
    args = parser.parse_args()

    tables = power_tables(
        args.baseline_win_rate,
        [points / 100 for points in args.gaps],  # points to win rate
        args.matches,
        args.power,
        args.correlation,
        args.simulations,
    )
    print("\n".join(power_table_lines(tables)))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(tables, indent=2) + "\n")
        print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
