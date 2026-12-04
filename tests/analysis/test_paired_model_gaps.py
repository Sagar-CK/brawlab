"""Tests for analysis/paired_model_gaps.py: paired setup bootstrap and gap tables."""

from __future__ import annotations

import json

import arena_eval_utils as utils
import paired_model_gaps as paired
import pytest

LOSSES = [("loss", "loss")]
WINS = [("win", "win")]


def test_identical_models_have_no_gap(fake_matches) -> None:
    """A model compared to itself has zero gaps and nothing significant."""
    matches = fake_matches((WINS + LOSSES) * 20)
    gaps = paired.gaps_on_same_setups(matches, matches, [6], samples=500)
    assert gaps["games"] == 80 and gaps["setups"] == 40
    for metric in utils.PER_MATCH_METRICS:
        assert gaps[metric]["gap"] == 0 and not gaps[metric]["significant"]


def test_clear_improvement_is_significant(fake_matches) -> None:
    """Winning 40% more setups gives the expected gaps; no games gives None."""
    baseline = fake_matches(WINS * 10 + LOSSES * 40)
    model = fake_matches(WINS * 30 + LOSSES * 20)
    gaps = paired.gaps_on_same_setups(baseline, model, [6], samples=1000)
    assert gaps["match_points"]["gap"] == pytest.approx(0.4)
    assert gaps["net_damage"]["gap"] == pytest.approx(80)
    assert gaps["stock_margin"]["gap"] == pytest.approx(1.6)
    assert all(gaps[metric]["significant"] for metric in utils.PER_MATCH_METRICS)
    assert paired.gaps_on_same_setups(baseline, model, [7]) is None


def test_slots_are_resampled_together(fake_matches) -> None:
    """Opposite slot results cancel within a setup, so the range has zero width."""
    baseline = fake_matches([("draw", "draw")] * 30)
    model = fake_matches([("win", "loss")] * 30)
    points = paired.gaps_on_same_setups(baseline, model, [6], samples=500)[
        "match_points"
    ]
    assert (points["gap"], points["low"], points["high"]) == (0, 0, 0)


def test_levels_are_resampled_separately(fake_matches) -> None:
    """Gaps that differ only between levels leave no uncertainty."""
    baseline = {**fake_matches(LOSSES * 20, 6), **fake_matches(LOSSES * 20, 7)}
    model = {**fake_matches(WINS * 20, 6), **fake_matches(LOSSES * 20, 7)}
    points = paired.gaps_on_same_setups(baseline, model, [6, 7], samples=500)[
        "match_points"
    ]
    assert points["gap"] == points["low"] == points["high"] == 0.5


def test_gap_table_and_json(tmp_path, fake_matches) -> None:
    """The table shows each pair, unplayed levels are marked, and JSON is saved."""
    models = {
        "base": fake_matches(WINS * 10 + LOSSES * 40),
        "better": fake_matches(WINS * 30 + LOSSES * 20),
    }
    pairs = utils.baseline_model_pairs(list(models), all_pairs=False)
    names = {6: "Hard", 7: "Extreme"}
    gaps = paired.pair_gaps_by_level(models, pairs, names, samples=1000)
    lines = utils.gap_table_lines(gaps)
    assert "better vs base" in lines[1] and "+40.0 [" in lines[1]
    assert lines[1].count("*") == 3
    assert "no games" in utils.gap_table_lines(gaps, "Extreme")[1]

    out_path = tmp_path / "nested" / "gaps.json"
    paired.save_gaps_json(gaps, out_path)
    saved = json.loads(out_path.read_text())["comparisons"][0]
    assert saved["levels"]["Hard"]["games"] == 100
    assert saved["levels"]["Extreme"] is None
