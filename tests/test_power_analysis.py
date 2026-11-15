"""Tests for analysis/power_analysis.py: joint win chances, power and both searches."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType

import pytest

ANALYSIS_DIR = Path(__file__).resolve().parents[1] / "analysis"


def import_analysis_module(name: str) -> ModuleType:
    """Import a script from analysis/, which is a folder of scripts, not a package.

    Args:
        name: The script's file name without ".py".

    Returns:
        The imported module.
    """
    if str(ANALYSIS_DIR) not in sys.path:
        sys.path.insert(0, str(ANALYSIS_DIR))
    return importlib.import_module(name)


power_analysis = import_analysis_module("power_analysis")

# Fewer fake experiments than the default, to keep the tests fast.
TEST_SIMULATIONS = 2_000


def formula_matches_needed(
    baseline_win_rate: float, gap: float, correlation: float, power: float = 0.8
) -> float:
    """Textbook normal-approximation answer, to check the simulation against.

    n = (z_alpha + z_power)^2 * variance of the per-match gap / gap^2.

    Args:
        baseline_win_rate: The baseline's true win rate.
        gap: The true gap in win rate.
        correlation: Correlation between the two models' wins on a match.
        power: Target power; only 0.8 is supported here.

    Returns:
        The approximate number of matches needed.
    """
    assert power == 0.8
    z_alpha, z_power = 1.959964, 0.841621
    probabilities = power_analysis.joint_win_probabilities(
        baseline_win_rate, baseline_win_rate + gap, correlation
    )
    # Per-match gap is +1 or -1 on split matches, so its variance is this.
    variance = probabilities[1] + probabilities[2] - gap**2
    return (z_alpha + z_power) ** 2 * variance / gap**2


def test_joint_win_probabilities_sum_and_margins() -> None:
    """The four chances sum to 1 and give back each model's win rate."""
    both, only_baseline, only_model, neither = power_analysis.joint_win_probabilities(
        0.2, 0.3, 0.25
    )
    assert both + only_baseline + only_model + neither == pytest.approx(1.0)
    assert both + only_baseline == pytest.approx(0.2)  # baseline wins
    assert both + only_model == pytest.approx(0.3)  # model wins


def test_joint_win_probabilities_independent() -> None:
    """With no correlation, both winning is the product of the win rates."""
    both = power_analysis.joint_win_probabilities(0.2, 0.3, 0.0)[0]
    assert both == pytest.approx(0.06)


def test_joint_win_probabilities_rejects_impossible_inputs() -> None:
    """Win rates outside [0, 1] and too-strong correlations are errors."""
    with pytest.raises(ValueError):
        power_analysis.joint_win_probabilities(1.2, 0.3, 0.0)
    with pytest.raises(ValueError):
        power_analysis.joint_win_probabilities(0.1, 0.9, 1.0)


def test_no_gap_is_rarely_detected() -> None:
    """With no true gap, the range clears 0 only by chance (about 2.5%)."""
    rate = power_analysis.detection_rate(0.2, 0.0, 500, simulations=TEST_SIMULATIONS)
    assert rate < 0.05


def test_huge_gap_is_always_detected() -> None:
    """A 50-point gap over 270 matches is proven every time."""
    rate = power_analysis.detection_rate(0.2, 0.5, 270, simulations=TEST_SIMULATIONS)
    assert rate == 1.0


def test_more_matches_detect_more_often() -> None:
    """The same gap is proven more often with more matches."""
    few = power_analysis.detection_rate(0.2, 0.05, 200, simulations=TEST_SIMULATIONS)
    many = power_analysis.detection_rate(0.2, 0.05, 2000, simulations=TEST_SIMULATIONS)
    assert few < many


def test_detection_rate_rejects_too_few_matches() -> None:
    """At least 2 matches are needed to compute a range."""
    with pytest.raises(ValueError):
        power_analysis.detection_rate(0.2, 0.05, 1)


@pytest.mark.parametrize("gap", [0.05, 0.10])
def test_matches_needed_agrees_with_formula(gap: float) -> None:
    """The simulated answer is within 15% of the textbook formula.

    Args:
        gap: The true gap in win rate.
    """
    simulated = power_analysis.matches_needed(
        0.19, gap, correlation=0.25, simulations=TEST_SIMULATIONS
    )
    expected = formula_matches_needed(0.19, gap, correlation=0.25)
    assert simulated == pytest.approx(expected, rel=0.15)


def test_matches_needed_out_of_reach() -> None:
    """A tiny gap with a small match limit has no answer."""
    assert (
        power_analysis.matches_needed(
            0.2, 0.005, max_matches=500, simulations=TEST_SIMULATIONS
        )
        is None
    )


def test_matches_needed_rejects_bad_settings() -> None:
    """A gap of 0 or less, or a power outside (0, 1), is an error."""
    with pytest.raises(ValueError):
        power_analysis.matches_needed(0.2, 0.0)
    with pytest.raises(ValueError):
        power_analysis.matches_needed(0.2, 0.05, target_power=1.0)


def test_smallest_detectable_gap_agrees_with_formula() -> None:
    """The smallest gap for 270 matches matches the formula's answer within 15%."""
    gap = power_analysis.smallest_detectable_gap(
        0.19, 270, correlation=0.25, simulations=TEST_SIMULATIONS
    )
    assert gap is not None
    # The formula's n at this gap should be about 270.
    assert formula_matches_needed(0.19, gap, 0.25) == pytest.approx(270, rel=0.15)


def test_smallest_detectable_gap_shrinks_with_more_matches() -> None:
    """More matches prove smaller gaps."""
    small = power_analysis.smallest_detectable_gap(
        0.19, 100, simulations=TEST_SIMULATIONS
    )
    large = power_analysis.smallest_detectable_gap(
        0.19, 1000, simulations=TEST_SIMULATIONS
    )
    assert small is not None and large is not None
    assert large < small


def test_power_tables_and_lines() -> None:
    """Both tables hold one row per input and print readable lines."""
    tables = power_analysis.power_tables(
        0.19, [0.05, 0.10], [270], simulations=TEST_SIMULATIONS
    )
    assert [row["gap"] for row in tables["matches_needed"]] == [0.05, 0.10]
    assert tables["smallest_detectable_gap"][0]["matches"] == 270

    lines = power_analysis.power_table_lines(tables)
    assert lines[0].startswith("Matches needed to prove a gap 80% of the time")
    assert "+5.0 pts" in lines[2]
    assert any(line.strip().startswith("270") for line in lines)
    assert all(row["matches"] is not None for row in tables["matches_needed"])
