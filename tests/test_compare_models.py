"""Tests for analysis/compare_models.py: bootstrap ranges, McNemar and gap tables."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

ANALYSIS_DIR = Path(__file__).resolve().parents[1] / "analysis"


def load_compare_models() -> ModuleType:
    """Import analysis/compare_models.py, which imports stats.py from its own folder.

    analysis/ is not a package, so its folder is put on sys.path, as it is when the
    script is run directly.

    Returns:
        The loaded compare_models module.
    """
    if str(ANALYSIS_DIR) not in sys.path:
        sys.path.insert(0, str(ANALYSIS_DIR))
    return importlib.import_module("compare_models")


cm = load_compare_models()


def fake_match(seed: int, level: int, won: bool) -> dict[str, object]:
    """Build one fake complete match row, as in an arena report.json.

    A win takes 3 lives with 300 damage dealt and 200 taken; a loss takes 1 life with
    200 dealt and 300 taken.

    Args:
        seed: Schedule seed of the match.
        level: Bot level of the opponent.
        won: Whether the model won the match.

    Returns:
        A match row with outcome, damage and lives taken filled in.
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


def table_of(wins: list[bool], level: int = 6) -> dict[tuple[int, int], object]:
    """Build a model's match table directly, one match per entry of `wins`.

    Args:
        wins: Whether the model won each match; match k gets seed k.
        level: Bot level of every match.

    Returns:
        Matches keyed by (seed, level), as stats.load_matches returns them.
    """
    return {(k, level): fake_match(k, level, won) for k, won in enumerate(wins)}


def test_mcnemar_known_values() -> None:
    """Exact McNemar p-values match the binomial distribution."""
    assert cm.mcnemar_p(0, 0) == 1.0  # no matches where only one model won
    assert cm.mcnemar_p(0, 10) == pytest.approx(2 / 1024)
    assert cm.mcnemar_p(18, 29) == pytest.approx(cm.mcnemar_p(29, 18))
    assert cm.mcnemar_p(18, 29) == pytest.approx(0.1439, abs=1e-3)
    assert cm.mcnemar_p(5, 5) == 1.0


def test_bootstrap_range() -> None:
    """Constant differences give a zero-width range; results are reproducible."""
    low, high = cm.bootstrap_range(np.full(50, 2.0))
    assert low == pytest.approx(2.0) and high == pytest.approx(2.0)

    diffs = np.array([1.0, -1.0, 0.0, 1.0, 0.0] * 20)
    assert cm.bootstrap_range(diffs) == cm.bootstrap_range(diffs)
    low, high = cm.bootstrap_range(diffs)
    assert low < diffs.mean() < high

    with pytest.raises(ValueError):
        cm.bootstrap_range(np.array([]))


def test_compare_identical_models() -> None:
    """A model compared to itself has zero gaps and nothing significant."""
    table = table_of([True, False] * 50)
    result = cm.compare(table, table, [6])
    assert result["matches"] == 100
    for metric in cm.METRICS:
        assert result[metric]["gap"] == 0.0
        assert not result[metric]["significant"]
    assert result["only_baseline_won"] == result["only_model_won"] == 0
    assert result["mcnemar_p"] == 1.0


def test_compare_clearly_better_model() -> None:
    """A model that wins 40 more of 100 matches has significant positive gaps."""
    baseline = table_of([True] * 20 + [False] * 80)
    model = table_of([True] * 60 + [False] * 40)
    result = cm.compare(baseline, model, [6])

    win = result["win_rate"]
    assert win["gap"] == pytest.approx(0.4)
    assert win["significant"] and win["low"] > 0
    assert result["damage_margin"]["gap"] == pytest.approx(80.0)  # 0.4 * 200
    assert result["lives_taken"]["gap"] == pytest.approx(0.8)  # 0.4 * 2
    assert result["only_baseline_won"] == 0
    assert result["only_model_won"] == 40
    assert result["mcnemar_p"] < 1e-6


def test_compare_uses_only_shared_matches() -> None:
    """Matches that only one model played are left out; too few gives None."""
    baseline = table_of([False] * 10)
    model = {**table_of([True] * 10), (99, 6): fake_match(99, 6, won=True)}
    assert cm.compare(baseline, model, [6])["matches"] == 10
    assert cm.compare(baseline, model, [7]) is None  # no matches at level 7


def test_comparison_pairs() -> None:
    """Default compares each model to the first; all_pairs compares every pair."""
    names = ["a", "b", "c"]
    assert cm.comparison_pairs(names, all_pairs=False) == [("a", "b"), ("a", "c")]
    assert cm.comparison_pairs(names, all_pairs=True) == [
        ("a", "b"),
        ("a", "c"),
        ("b", "c"),
    ]
    assert cm.comparison_pairs(["a"], all_pairs=True) == []


def test_gap_table_and_saving(tmp_path: Path) -> None:
    """The gap table shows each pair with marks, and the JSON keeps the details.

    Args:
        tmp_path: Temporary folder provided by pytest.
    """
    data = {
        "base": table_of([True] * 20 + [False] * 80),
        "same": table_of([True] * 20 + [False] * 80),
        "better": table_of([True] * 60 + [False] * 40),
    }
    pairs = cm.comparison_pairs(list(data), all_pairs=False)
    comparisons = cm.gap_summary(data, pairs, levels={6: "Hard"})
    lines = cm.gap_table(comparisons)

    assert "same vs base" in lines[1] and "+0 pts [+0, +0] " in lines[1]
    assert "better vs base" in lines[2] and "+40 pts" in lines[2]
    assert lines[2].count("*") == 3  # all three metrics are significant

    out = tmp_path / "nested" / "results.json"  # parent folder does not exist yet
    cm.save_comparisons(comparisons, out)
    saved = json.loads(out.read_text())
    better = saved["comparisons"][1]
    assert better["baseline"] == "base" and better["model"] == "better"
    assert better["levels"]["Hard"]["only_model_won"] == 40
    assert better["levels"]["All levels"]["win_rate"]["significant"] is True


def test_gap_table_no_shared_matches() -> None:
    """A pair with no matches in common is shown as such, not as a zero gap."""
    data = {"a": table_of([True] * 5, level=6), "b": table_of([True] * 5, level=7)}
    comparisons = cm.gap_summary(data, [("a", "b")])
    assert "no shared matches" in cm.gap_table(comparisons)[1]
