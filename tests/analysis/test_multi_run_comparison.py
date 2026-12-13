"""Tests for analysis/multi_run_comparison.py: two-level bootstrap over runs."""

from __future__ import annotations

import multi_run_comparison as multi
import numpy as np
import pytest


@pytest.fixture
def run_with_rate(fake_matches):
    """Provide a function that builds a run winning the first share of 100 setups."""

    def build(rate: float):
        wins = round(rate * 100)
        return fake_matches([("win", "win")] * wins + [("loss", "loss")] * (100 - wins))

    return build


def test_group_runs_by_model() -> None:
    """Repeating a model's name adds a run; models keep first-seen order."""
    grouped = multi.group_runs_by_model([("b", "b1"), ("a", "a1"), ("b", "b2,b2x")])
    assert grouped == {"b": ["b1", "b2,b2x"], "a": ["a1"]}
    assert list(grouped) == ["b", "a"]


def test_resampled_means_picks_runs() -> None:
    """Means use the weighted setups and the runs drawn for each sample."""
    values = np.array([[1.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    weights = np.full((2, 3), 1 / 3)
    means = multi.resampled_means(values, weights, np.array([[0, 1], [1, 1]]))
    assert means == pytest.approx([0.5, 1 / 3])


def test_combined_points_averages_runs(run_with_rate) -> None:
    """The combined rate is the average of the runs' rates."""
    runs = [run_with_rate(rate) for rate in (0.1, 0.2, 0.3)]
    result = multi.combined_points(runs, [6], samples=1000)
    assert result["runs"] == 3 and result["games"] == 200
    assert result["per_run"] == pytest.approx([0.1, 0.2, 0.3])
    assert result["points_rate"] == pytest.approx(0.2)
    assert result["low"] < 0.2 < result["high"]
    assert multi.combined_points(runs, [7]) is None


def test_disagreeing_runs_give_wider_range(run_with_rate) -> None:
    """Runs that disagree give a wider range than runs that agree, same average."""
    narrow = multi.combined_points([run_with_rate(0.2)] * 3, [6], samples=2000)
    wide = multi.combined_points(
        [run_with_rate(rate) for rate in (0.05, 0.2, 0.35)], [6], samples=2000
    )
    assert wide["high"] - wide["low"] > narrow["high"] - narrow["low"]


def test_gaps_across_runs(run_with_rate) -> None:
    """Clear gaps are significant; the same baseline against noisy runs is not."""
    baseline = [run_with_rate(0.18), run_with_rate(0.2)]
    model = [run_with_rate(rate) for rate in (0.58, 0.62, 0.6)]
    gaps = multi.gaps_across_runs(baseline, model, [6], samples=2000)
    assert gaps["baseline_runs"] == 2 and gaps["model_runs"] == 3
    assert gaps["match_points"]["gap"] == pytest.approx(0.41)
    assert gaps["match_points"]["significant"]
    noisy = [run_with_rate(rate) for rate in (0.02, 0.26, 0.5)]
    gaps = multi.gaps_across_runs([run_with_rate(0.2)] * 3, noisy, [6], samples=2000)
    assert not gaps["match_points"]["significant"]


def test_gaps_identical(run_with_rate) -> None:
    """Identical sets of runs have no gap."""
    runs = [run_with_rate(0.2), run_with_rate(0.3)]
    gaps = multi.gaps_across_runs(runs, runs, [6], samples=500)
    assert gaps["net_damage"]["gap"] == 0 and not gaps["net_damage"]["significant"]


def test_tables_and_layout(run_with_rate) -> None:
    """Both tables print every model, padding models with fewer runs."""
    runs = {"base": [run_with_rate(0.2)] * 2, "single": [run_with_rate(0.6)]}
    points = multi.combined_points_by_level(runs, {6: "Hard"}, samples=500)
    lines = multi.combined_points_table_lines(points)
    assert "Run 1" in lines[0] and "Run 2" in lines[0]
    assert lines[2].index("60% [") == lines[1].index("20% [")
    gaps = multi.gaps_across_runs_by_level(runs, [("base", "single")], {6: "Hard"}, 500)
    assert gaps[0]["levels"]["Hard"]["match_points"]["significant"]
