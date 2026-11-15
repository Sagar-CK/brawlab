"""Tests for analysis/paired_model_gaps.py: bootstrap ranges, McNemar, gap tables."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

ANALYSIS_DIR = Path(__file__).resolve().parents[1] / "analysis"


def import_analysis_module(name: str) -> ModuleType:
    """Import a script from analysis/, which is a folder of scripts, not a package.

    The folder is put on sys.path, as it is when a script there is run directly, so
    paired_model_gaps.py can import win_rate_ranges.py next to it.

    Args:
        name: The script's file name without ".py".

    Returns:
        The imported module.
    """
    if str(ANALYSIS_DIR) not in sys.path:
        sys.path.insert(0, str(ANALYSIS_DIR))
    return importlib.import_module(name)


paired_model_gaps = import_analysis_module("paired_model_gaps")


def fake_match(seed: int, level: int, won: bool) -> dict[str, object]:
    """Build one fake complete match result, as in an arena report.json.

    A win takes 3 lives with 300 damage dealt and 200 taken; a loss takes 1 life with
    200 dealt and 300 taken.

    Args:
        seed: Schedule seed of the match.
        level: Bot level of the opponent.
        won: Whether the model won the match.

    Returns:
        A match result with outcome, damage and lives taken filled in.
    """
    return {
        "seed": seed,
        "level": level,
        "complete": True,
        "outcome": "win" if won else "loss",
        "damage_dealt": 300.0 if won else 200.0,
        "damage_taken": 200.0 if won else 300.0,
        "stocks_taken": 3 if won else 1,
    }


def fake_model_matches(
    wins: list[bool], level: int = 6
) -> dict[tuple[int, int], object]:
    """Build one model's matches directly, one match per entry of `wins`.

    Args:
        wins: Whether the model won each match; match number k gets seed k.
        level: Bot level of every match.

    Returns:
        Matches keyed by (seed, level), as load_arena_matches returns them.
    """
    return {
        (seed, level): fake_match(seed, level, won) for seed, won in enumerate(wins)
    }


def test_mcnemar_exact_p_value_known_values() -> None:
    """Exact McNemar p-values match the binomial distribution."""
    p_value = paired_model_gaps.mcnemar_exact_p_value
    assert p_value(0, 0) == 1.0  # no matches where only one model won
    assert p_value(0, 10) == pytest.approx(2 / 1024)
    assert p_value(18, 29) == pytest.approx(p_value(29, 18))
    assert p_value(18, 29) == pytest.approx(0.1439, abs=1e-3)
    assert p_value(5, 5) == 1.0


def test_bootstrap_mean_range() -> None:
    """Constant differences give a zero-width range; results are reproducible."""
    bootstrap = paired_model_gaps.bootstrap_mean_range
    low, high = bootstrap(np.full(50, 2.0))
    assert low == pytest.approx(2.0) and high == pytest.approx(2.0)

    per_match_diffs = np.array([1.0, -1.0, 0.0, 1.0, 0.0] * 20)
    assert bootstrap(per_match_diffs) == bootstrap(per_match_diffs)
    low, high = bootstrap(per_match_diffs)
    assert low < per_match_diffs.mean() < high

    with pytest.raises(ValueError):
        bootstrap(np.array([]))


def test_identical_models_have_no_gap() -> None:
    """A model compared to itself has zero gaps and nothing significant."""
    matches = fake_model_matches([True, False] * 50)
    pair_gaps = paired_model_gaps.gaps_on_shared_matches(matches, matches, [6])
    assert pair_gaps["matches"] == 100
    for metric in paired_model_gaps.PER_MATCH_METRICS:
        assert pair_gaps[metric]["gap"] == 0.0
        assert not pair_gaps[metric]["significant"]
    assert pair_gaps["only_baseline_won"] == pair_gaps["only_model_won"] == 0
    assert pair_gaps["mcnemar_p"] == 1.0


def test_clearly_better_model_has_significant_gaps() -> None:
    """A model that wins 40 more of 100 matches has significant positive gaps."""
    baseline_matches = fake_model_matches([True] * 20 + [False] * 80)
    model_matches = fake_model_matches([True] * 60 + [False] * 40)
    pair_gaps = paired_model_gaps.gaps_on_shared_matches(
        baseline_matches, model_matches, [6]
    )

    win_rate_gap = pair_gaps["win_rate"]
    assert win_rate_gap["gap"] == pytest.approx(0.4)
    assert win_rate_gap["significant"] and win_rate_gap["low"] > 0
    assert pair_gaps["damage_margin"]["gap"] == pytest.approx(80.0)  # 0.4 * 200
    assert pair_gaps["lives_taken"]["gap"] == pytest.approx(0.8)  # 0.4 * 2
    assert pair_gaps["only_baseline_won"] == 0
    assert pair_gaps["only_model_won"] == 40
    assert pair_gaps["mcnemar_p"] < 1e-6


def test_only_shared_matches_are_compared() -> None:
    """Matches that only one model played are left out; too few gives None."""
    baseline_matches = fake_model_matches([False] * 10)
    model_matches = {
        **fake_model_matches([True] * 10),
        (99, 6): fake_match(99, 6, won=True),  # the baseline never played this one
    }
    gaps = paired_model_gaps.gaps_on_shared_matches
    assert gaps(baseline_matches, model_matches, [6])["matches"] == 10
    assert gaps(baseline_matches, model_matches, [7]) is None  # none at level 7


def test_baseline_model_pairs() -> None:
    """Default compares each model to the first; all_pairs compares every pair."""
    pairs = paired_model_gaps.baseline_model_pairs
    models = ["a", "b", "c"]
    assert pairs(models, all_pairs=False) == [("a", "b"), ("a", "c")]
    assert pairs(models, all_pairs=True) == [("a", "b"), ("a", "c"), ("b", "c")]
    assert pairs(["a"], all_pairs=True) == []


def test_gap_table_and_json(tmp_path: Path) -> None:
    """The gap table shows each pair with marks, and the JSON keeps the details.

    Args:
        tmp_path: Temporary folder provided by pytest.
    """
    matches_by_model = {
        "base": fake_model_matches([True] * 20 + [False] * 80),
        "same": fake_model_matches([True] * 20 + [False] * 80),
        "better": fake_model_matches([True] * 60 + [False] * 40),
    }
    pairs = paired_model_gaps.baseline_model_pairs(
        list(matches_by_model), all_pairs=False
    )
    all_pair_gaps = paired_model_gaps.pair_gaps_by_level(
        matches_by_model, pairs, level_names={6: "Hard"}
    )
    lines = paired_model_gaps.gap_table_lines(all_pair_gaps)

    assert "same vs base" in lines[1] and "+0 pts [+0, +0] " in lines[1]
    assert "better vs base" in lines[2] and "+40 pts" in lines[2]
    assert lines[2].count("*") == 3  # all three metrics are significant

    out_path = tmp_path / "nested" / "gaps.json"  # parent folder does not exist yet
    paired_model_gaps.save_gaps_json(all_pair_gaps, out_path)
    saved = json.loads(out_path.read_text())
    better = saved["comparisons"][1]
    assert better["baseline"] == "base" and better["model"] == "better"
    assert better["levels"]["Hard"]["only_model_won"] == 40
    assert better["levels"]["All levels"]["win_rate"]["significant"] is True


def test_gap_table_without_shared_matches() -> None:
    """A pair with no matches in common is shown as such, not as a zero gap."""
    matches_by_model = {
        "a": fake_model_matches([True] * 5, level=6),
        "b": fake_model_matches([True] * 5, level=7),
    }
    all_pair_gaps = paired_model_gaps.pair_gaps_by_level(matches_by_model, [("a", "b")])
    assert "no shared matches" in paired_model_gaps.gap_table_lines(all_pair_gaps)[1]
