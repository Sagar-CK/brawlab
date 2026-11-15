"""Tests for analysis/multi_run_comparison.py: two-level bootstrap over runs."""

from __future__ import annotations

from typing import Any

import multi_run_comparison
import numpy as np
import pytest
from arena_eval_utils import ModelMatches


def fake_run(wins: list[bool], level: int = 6) -> ModelMatches:
    """Build one training run's matches, one match per entry of `wins`.

    A win takes 3 lives with 300 damage dealt and 200 taken; a loss takes 1 life with
    200 dealt and 300 taken.

    Args:
        wins: Whether the run won each match; match number k gets seed k.
        level: Bot level of every match.

    Returns:
        Matches keyed by (seed, level), as load_arena_matches returns them.
    """
    matches: ModelMatches = {}
    for seed, won in enumerate(wins):
        match: dict[str, Any] = {
            "seed": seed,
            "level": level,
            "complete": True,
            "outcome": "win" if won else "loss",
            "damage_dealt": 300.0 if won else 200.0,
            "damage_taken": 200.0 if won else 300.0,
            "stocks_taken": 3 if won else 1,
        }
        matches[(seed, level)] = match
    return matches


def run_with_win_rate(win_rate: float, matches: int = 200) -> ModelMatches:
    """Build a run that wins exactly the first win_rate share of its matches.

    Args:
        win_rate: Share of matches won, between 0 and 1.
        matches: Number of matches.

    Returns:
        The run's matches.
    """
    wins = round(win_rate * matches)
    return fake_run([True] * wins + [False] * (matches - wins))


def test_group_runs_by_model() -> None:
    """Repeating a model's name adds a run; models keep first-seen order."""
    grouped = multi_run_comparison.group_runs_by_model(
        [("b", "b1"), ("a", "a1"), ("b", "b2,b2x")]
    )
    assert grouped == {"b": ["b1", "b2,b2x"], "a": ["a1"]}
    assert list(grouped) == ["b", "a"]


def test_shared_match_keys_needs_every_run() -> None:
    """Only matches played by every run, at the chosen levels, are kept."""
    run_1 = fake_run([True] * 5)
    run_2 = fake_run([True] * 3)  # seeds 0-2 only
    keys = multi_run_comparison.shared_match_keys([run_1, run_2], [6])
    assert keys == [(0, 6), (1, 6), (2, 6)]
    assert multi_run_comparison.shared_match_keys([run_1, run_2], [7]) == []


def test_resampled_means_without_resampling() -> None:
    """Identity draws give the plain average of the table."""
    values = np.array([[1.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    match_indices = np.array([[0, 1, 2]])
    run_indices = np.array([[0, 1]])
    means = multi_run_comparison.resampled_means(values, match_indices, run_indices)
    assert means.tolist() == [pytest.approx(0.5)]


def test_combined_win_rate_averages_runs() -> None:
    """The combined win rate is the average of the runs' win rates."""
    runs = [run_with_win_rate(0.10), run_with_win_rate(0.20), run_with_win_rate(0.30)]
    result = multi_run_comparison.combined_win_rate(runs, [6])
    assert result["runs"] == 3 and result["matches"] == 200
    assert result["per_run"] == pytest.approx([0.10, 0.20, 0.30])
    assert result["win_rate"] == pytest.approx(0.20)
    assert result["low"] < 0.20 < result["high"]


def test_disagreeing_runs_give_wider_range() -> None:
    """Runs that disagree give a wider range than runs that agree, same average."""
    agreeing = [run_with_win_rate(0.20) for _ in range(3)]
    disagreeing = [
        run_with_win_rate(0.05),
        run_with_win_rate(0.20),
        run_with_win_rate(0.35),
    ]
    narrow = multi_run_comparison.combined_win_rate(agreeing, [6])
    wide = multi_run_comparison.combined_win_rate(disagreeing, [6])
    assert narrow["win_rate"] == pytest.approx(wide["win_rate"])
    assert wide["high"] - wide["low"] > narrow["high"] - narrow["low"]


def test_combined_win_rate_too_few_matches() -> None:
    """Runs sharing fewer than 2 matches give None."""
    assert multi_run_comparison.combined_win_rate([fake_run([True])], [6]) is None


def test_gaps_across_runs_clear_improvement() -> None:
    """A model whose every run is much better has significant positive gaps."""
    baseline = [run_with_win_rate(0.18), run_with_win_rate(0.20)]
    model = [run_with_win_rate(0.58), run_with_win_rate(0.62), run_with_win_rate(0.60)]
    gaps = multi_run_comparison.gaps_across_runs(baseline, model, [6])
    assert gaps["baseline_runs"] == 2 and gaps["model_runs"] == 3
    assert gaps["win_rate"]["gap"] == pytest.approx(0.41)
    assert gaps["win_rate"]["significant"]
    assert gaps["damage_margin"]["gap"] == pytest.approx(82.0)  # 0.41 * 200
    assert gaps["lives_taken"]["significant"]


def test_gaps_across_runs_noisy_runs_not_significant() -> None:
    """The same average gap is not proven when the model's runs disagree a lot."""
    baseline = [run_with_win_rate(0.20) for _ in range(3)]
    model = [run_with_win_rate(0.02), run_with_win_rate(0.26), run_with_win_rate(0.50)]
    gaps = multi_run_comparison.gaps_across_runs(baseline, model, [6])
    assert gaps["win_rate"]["gap"] == pytest.approx(0.06)
    assert not gaps["win_rate"]["significant"]


def test_gaps_across_runs_identical() -> None:
    """A model compared to itself has zero gaps."""
    runs = [run_with_win_rate(0.2), run_with_win_rate(0.3)]
    gaps = multi_run_comparison.gaps_across_runs(runs, runs, [6])
    for metric in ("win_rate", "damage_margin", "lives_taken"):
        assert gaps[metric]["gap"] == pytest.approx(0.0)
        assert not gaps[metric]["significant"]


def test_tables_and_layout() -> None:
    """Both tables print every model, padding models with fewer runs."""
    runs_by_model = {
        "base": [run_with_win_rate(0.2), run_with_win_rate(0.2)],
        "single": [run_with_win_rate(0.6)],
    }
    win_rates = multi_run_comparison.combined_win_rates_by_level(
        runs_by_model, level_names={6: "Hard"}
    )
    lines = multi_run_comparison.combined_win_rate_table_lines(win_rates)
    assert "Run 1" in lines[0] and "Run 2" in lines[0]
    assert lines[1].startswith("base") and "20% [" in lines[1]
    # The single-run model's Combined column lines up with the two-run model's.
    assert lines[2].index("60% [") == lines[1].index("20% [")

    all_pair_gaps = multi_run_comparison.gaps_across_runs_by_level(
        runs_by_model, [("base", "single")], level_names={6: "Hard"}
    )
    assert all_pair_gaps[0]["levels"]["Hard"]["win_rate"]["significant"]
