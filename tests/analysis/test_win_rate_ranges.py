"""Tests for analysis/win_rate_ranges.py: Wilson intervals and fake arena reports."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import arena_eval_utils
import pytest
import win_rate_ranges


def test_wilson_interval_known_values() -> None:
    """The interval matches reference values computed by hand."""
    low, high = win_rate_ranges.wilson_interval(61, 270)
    assert low == pytest.approx(0.1803, abs=1e-3)
    assert high == pytest.approx(0.2797, abs=1e-3)

    low, high = win_rate_ranges.wilson_interval(2, 10)
    assert low == pytest.approx(0.0567, abs=1e-3)
    assert high == pytest.approx(0.5098, abs=1e-3)


def test_wilson_interval_edges() -> None:
    """No matches gives None; 0 or all wins keep the range inside [0, 1]."""
    assert win_rate_ranges.wilson_interval(0, 0) is None

    low, high = win_rate_ranges.wilson_interval(0, 30)
    assert low == 0.0
    assert 0 < high < 0.15

    low, high = win_rate_ranges.wilson_interval(30, 30)
    assert high == 1.0
    assert 0.85 < low < 1


def test_wilson_interval_rejects_bad_counts() -> None:
    """More wins than matches, or negative wins, is an error."""
    with pytest.raises(ValueError):
        win_rate_ranges.wilson_interval(11, 10)
    with pytest.raises(ValueError):
        win_rate_ranges.wilson_interval(-1, 10)


def test_more_matches_give_narrower_range() -> None:
    """The same win rate over more matches gives a narrower range."""
    few_low, few_high = win_rate_ranges.wilson_interval(2, 10)
    many_low, many_high = win_rate_ranges.wilson_interval(200, 1000)
    assert many_high - many_low < few_high - few_low


def test_win_rate_table_from_fake_reports(
    tmp_path: Path, write_fake_report: Callable[..., None]
) -> None:
    """Skipped matches are dropped and each table row shows the expected range.

    Args:
        tmp_path: Temporary folder provided by pytest.
        write_fake_report: Fixture that writes a fake arena report.json.
    """
    write_fake_report(tmp_path / "a", {6: 9, 7: 6, 8: 3})
    matches = arena_eval_utils.load_arena_matches(str(tmp_path / "a"))
    assert len(matches) == 90  # the crashed and unfinished matches are skipped

    win_rates = win_rate_ranges.win_rates_by_level({"a": matches})
    lines = win_rate_ranges.win_rate_table_lines(win_rates)
    assert "30% [17-48%] (9/30)" in lines[1]  # Hard
    assert "20% [13-29%] (18/90)" in lines[4]  # all levels pooled


def test_save_win_rates_json(
    tmp_path: Path, write_fake_report: Callable[..., None]
) -> None:
    """The saved JSON holds the same numbers as the table, for every model.

    Args:
        tmp_path: Temporary folder provided by pytest.
        write_fake_report: Fixture that writes a fake arena report.json.
    """
    write_fake_report(tmp_path / "a", {6: 9, 7: 6, 8: 3})
    write_fake_report(tmp_path / "b", {6: 12})
    matches_by_model = {
        "a": arena_eval_utils.load_arena_matches(str(tmp_path / "a")),
        "b": arena_eval_utils.load_arena_matches(str(tmp_path / "b")),
    }
    out_path = tmp_path / "nested" / "win_rates.json"  # parent does not exist yet
    win_rates = win_rate_ranges.win_rates_by_level(matches_by_model)
    win_rate_ranges.save_win_rates_json(win_rates, out_path)

    saved = json.loads(out_path.read_text())
    assert saved["confidence"] == 0.95
    hard = saved["models"]["a"]["Hard"]
    assert hard["wins"] == 9 and hard["matches"] == 30
    assert hard["win_rate"] == pytest.approx(0.3)
    assert hard["low"] == pytest.approx(0.1666, abs=1e-3)
    assert hard["high"] == pytest.approx(0.4788, abs=1e-3)
    assert saved["models"]["b"]["Extreme"] is None  # b never played Extreme
