"""Tests for analysis/win_rate_ranges.py: outcome counts, points and their ranges."""

from __future__ import annotations

import json

import win_rate_ranges


def test_points_range_counts_draws_as_half(fake_matches) -> None:
    """Points, outcomes and games are totals over both slots."""
    matches = fake_matches([("win", "draw"), ("loss", "win")])
    result = win_rate_ranges.points_range(matches, [6], samples=500)
    assert result["games"] == 4 and result["points"] == 2.5
    assert result["outcomes"] == {"win": 2, "draw": 1, "loss": 1}
    assert result["low"] <= 2.5 <= result["high"]
    assert win_rate_ranges.points_range(matches, [7]) is None


def test_table_and_json(tmp_path, fake_matches) -> None:
    """The table shows points and records; the JSON holds the same numbers."""
    models = {"a": fake_matches([("win", "win")] * 10)}
    names = {6: "Hard", 7: "Extreme"}
    points = win_rate_ranges.points_by_level(models, names, samples=200)
    lines = win_rate_ranges.points_table_lines(points)
    assert "20.0/20 [20.0-20.0] (20-0-0)" in lines[1]
    assert lines[2].split() == ["Extreme", "-"]
    out_path = tmp_path / "nested" / "points.json"
    win_rate_ranges.save_points_json(points, out_path)
    saved = json.loads(out_path.read_text())
    assert saved["confidence"] == 0.95
    assert saved["models"]["a"]["Hard"]["points"] == 20
