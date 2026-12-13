"""Tests for analysis/paired_model_gaps.py: paired setup bootstrap and gap tables."""

from __future__ import annotations

import json

import arena_eval_utils as utils
import numpy as np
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
    assert lines[1].count("*") == 3  # pooled: never "**"
    assert utils.gap_table_lines(gaps, "Hard")[1].count("**") == 3
    assert "no games" in utils.gap_table_lines(gaps, "Extreme")[1]

    out_path = tmp_path / "nested" / "gaps.json"
    paired.save_gaps_json(gaps, out_path)
    saved = json.loads(out_path.read_text())["comparisons"][0]
    assert saved["levels"]["Hard"]["games"] == 100
    assert saved["levels"]["Extreme"] is None


def test_holm_adjust_known_values() -> None:
    """Adjusted values match a hand calculation, stay ordered and stop at 1."""
    adjusted = paired.holm_adjust([0.01, 0.04, 0.03, 0.005])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert paired.holm_adjust([0.9, 0.8]) == [1.0, 1.0]
    assert paired.holm_adjust([]) == []


def test_sign_flip_known_values() -> None:
    """p-values match exact enumeration; no difference gives 1."""
    diffs = np.array([np.ones(6), np.zeros(6), [1.0, -1, 1, -1, 1, -1]])
    p_values = paired.sign_flip_p_values(diffs, samples=50_000)
    assert p_values[0] == pytest.approx(2 / 2**6, abs=0.003)  # all flips agree
    assert p_values[1] == p_values[2] == 1.0
    strong = paired.sign_flip_p_values(np.ones((1, 50)), samples=999)
    assert strong[0] == pytest.approx(1 / 1000)  # never exactly 0


def test_sign_flip_false_positive_rate() -> None:
    """Equal models are flagged about 5% of the time at the 0.05 level."""
    rng = np.random.default_rng(1)
    diffs = rng.normal(size=(1000, 50))  # 1,000 independent null experiments
    p_values = paired.sign_flip_p_values(diffs, samples=4000)
    assert 0.03 < (p_values < 0.05).mean() < 0.07


def test_holm_family_is_single_levels_by_metrics(fake_matches) -> None:
    """The family is played levels x metrics; pooled and unplayed are excluded."""
    baseline = {**fake_matches(LOSSES * 20, 6), **fake_matches(LOSSES * 20, 7)}
    model = {**fake_matches(WINS * 20, 6), **fake_matches(LOSSES * 20, 7)}
    names = {6: "Hard", 7: "Extreme", 8: "Chosen"}
    [pair] = paired.pair_gaps_by_level(
        {"base": baseline, "new": model}, [("base", "new")], names, samples=2000
    )
    hard, extreme = pair["levels"]["Hard"], pair["levels"]["Extreme"]
    for metric in utils.PER_MATCH_METRICS:
        assert hard[metric]["holm_family_size"] == 6
        assert hard[metric]["p_holm"] >= hard[metric]["p_value"]
        assert hard[metric]["significant_holm"]
        assert not extreme[metric]["significant_holm"]
        assert "p_holm" not in pair["levels"]["All levels"][metric]
    assert pair["levels"]["Chosen"] is None
