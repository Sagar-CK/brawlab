"""Tests for analysis/game_rates.py: rates, damage per kill, slot gap, decision time."""

from __future__ import annotations

import json

import game_rates
import pytest


def test_rates_count_the_right_games(fake_matches) -> None:
    """Each rate counts its own kind of game, over both slots."""
    matches = fake_matches([("win", "loss"), ("win", "draw")])
    # A win here takes 2 lives and loses 0, a loss the opposite, a draw 1 each.
    matches["s6-000", 0]["seconds"] = 480.016
    matches["s6-001", 0]["stocks_taken"] = 1
    result = game_rates.game_rates(matches, [6], samples=200)
    assert result["games"] == 4
    assert result["time_limit_rate"]["value"] == 0.25
    assert result["clean_win_rate"]["value"] == 0.5
    # The edited win (1 taken, 0 lost) and the draw (1 each) end at most one life apart.
    assert result["close_game_rate"]["value"] == 0.5
    for name in game_rates.GAME_SHARES:
        assert result[name]["low"] <= result[name]["value"] <= result[name]["high"]
    assert game_rates.game_rates(matches, [7]) is None


def test_damage_per_kill_is_a_ratio_of_totals(fake_matches) -> None:
    """Total damage over total lives taken, and None when no lives were taken."""
    matches = fake_matches([("win", "loss")])
    # Damage dealt 250 + 150, lives taken 2 + 0.
    result = game_rates.game_rates(matches, [6], samples=200)
    assert result["damage_per_kill"]["value"] == pytest.approx(200.0)
    losses = fake_matches([("loss", "loss")])
    assert game_rates.game_rates(losses, [6], samples=50)["damage_per_kill"] is None


def test_slot_gap(fake_matches) -> None:
    """Slot 0 always wins and slot 1 always loses: a gap of one point per game."""
    matches = fake_matches([("win", "loss")] * 5)
    result = game_rates.game_rates(matches, [6], samples=200)
    assert result["slot_points"] == {"slot_0": 1.0, "slot_1": 0.0}
    assert result["slot_gap"] == {"value": 1.0, "low": 1.0, "high": 1.0}


def test_decision_time_needs_every_game(fake_matches) -> None:
    """The median is shown only when every game recorded a decision time."""
    matches = fake_matches([("win", "win"), ("win", "win")])
    for index, match in enumerate(matches.values()):
        match["decision_ms"] = float(index)
    assert game_rates.game_rates(matches, [6], samples=50)["decision_ms"] == 1.5
    matches["s6-000", 0]["decision_ms"] = None
    assert game_rates.game_rates(matches, [6], samples=50)["decision_ms"] is None


def test_table_and_json(tmp_path, fake_matches) -> None:
    """The tables show every section; the JSON holds the same numbers."""
    models = {"a": fake_matches([("win", "win")] * 10)}
    rates = game_rates.rates_by_level(models, {6: "Hard", 7: "Extreme"}, samples=100)
    lines = game_rates.rates_table_lines(rates)
    for _, title in game_rates.SECTIONS:
        assert title in lines
    clean = lines.index(game_rates.SECTIONS[1][1])
    assert lines[clean + 2].split() == ["Hard", "100%", "[100-100]"]
    assert lines[clean + 3].split() == ["Extreme", "-"]
    out_path = tmp_path / "rates.json"
    game_rates.save_rates_json(rates, out_path)
    saved = json.loads(out_path.read_text())
    assert saved["models"]["a"]["Hard"]["clean_win_rate"]["value"] == 1.0
