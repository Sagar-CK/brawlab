"""Tests for analysis/stats.py: known Wilson intervals and fake arena reports."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

STATS_PATH = Path(__file__).resolve().parents[1] / "analysis" / "stats.py"


def load_stats() -> ModuleType:
    """Import analysis/stats.py by path, since analysis/ is not a package.

    Returns:
        The loaded stats module.
    """
    spec = importlib.util.spec_from_file_location("analysis_stats", STATS_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stats = load_stats()


def write_fake_report(
    folder: Path, wins_per_level: dict[int, int], n: int = 30
) -> None:
    """Write a fake arena report.json with a fixed number of wins per bot level.

    Each level gets n complete matches with seeds 0..n-1; the first `wins` of them are
    wins and the rest are losses. One crashed match and one unfinished match are added
    as well, which the loader must skip.

    Args:
        folder: Folder to create; report.json is written inside it.
        wins_per_level: Number of wins for each bot level.
        n: Number of complete matches per level.
    """
    matches = [
        {
            "seed": k,
            "level": level,
            "complete": True,
            "outcome": "win" if k < wins else "loss",
        }
        for level, wins in wins_per_level.items()
        for k in range(n)
    ]
    matches.append({"seed": 999, "level": 6, "error": "crashed"})
    matches.append({"seed": 998, "level": 6, "complete": False, "outcome": "loss"})
    folder.mkdir()
    (folder / "report.json").write_text(json.dumps({"matches": matches}))


def test_wilson_known_values() -> None:
    """The interval matches reference values computed by hand."""
    low, high = stats.wilson(61, 270)
    assert low == pytest.approx(0.1803, abs=1e-3)
    assert high == pytest.approx(0.2797, abs=1e-3)

    low, high = stats.wilson(2, 10)
    assert low == pytest.approx(0.0567, abs=1e-3)
    assert high == pytest.approx(0.5098, abs=1e-3)


def test_wilson_edges() -> None:
    """No matches gives None; 0 or all wins keep the range inside [0, 1]."""
    assert stats.wilson(0, 0) is None

    low, high = stats.wilson(0, 30)
    assert low == 0.0
    assert 0 < high < 0.15

    low, high = stats.wilson(30, 30)
    assert high == 1.0
    assert 0.85 < low < 1


def test_wilson_rejects_bad_counts() -> None:
    """More wins than matches, or negative wins, is an error."""
    with pytest.raises(ValueError):
        stats.wilson(11, 10)
    with pytest.raises(ValueError):
        stats.wilson(-1, 10)


def test_more_matches_narrower_range() -> None:
    """The same win rate over more matches gives a narrower range."""
    small_low, small_high = stats.wilson(2, 10)
    big_low, big_high = stats.wilson(200, 1000)
    assert big_high - big_low < small_high - small_low


def test_table_from_fake_reports(tmp_path: Path) -> None:
    """Skipped matches are dropped and each table row shows the expected range.

    Args:
        tmp_path: Temporary folder provided by pytest.
    """
    write_fake_report(tmp_path / "a", {6: 9, 7: 6, 8: 3})
    data = stats.load_matches(str(tmp_path / "a"))
    assert len(data) == 90  # the crashed and unfinished matches are skipped

    lines = stats.win_table(stats.win_summary({"a": data}))
    assert "30% [17-48%] (9/30)" in lines[1]  # Hard
    assert "20% [13-29%] (18/90)" in lines[4]  # all levels pooled


def test_save_summary(tmp_path: Path) -> None:
    """The saved JSON holds the same numbers as the table, for every model.

    Args:
        tmp_path: Temporary folder provided by pytest.
    """
    write_fake_report(tmp_path / "a", {6: 9, 7: 6, 8: 3})
    write_fake_report(tmp_path / "b", {6: 12})
    data = {
        "a": stats.load_matches(str(tmp_path / "a")),
        "b": stats.load_matches(str(tmp_path / "b")),
    }
    out = tmp_path / "nested" / "results.json"  # parent folder does not exist yet
    stats.save_summary(stats.win_summary(data), out)

    saved = json.loads(out.read_text())
    assert saved["confidence"] == 0.95
    hard = saved["models"]["a"]["Hard"]
    assert hard["wins"] == 9 and hard["matches"] == 30
    assert hard["win_rate"] == pytest.approx(0.3)
    assert hard["low"] == pytest.approx(0.1666, abs=1e-3)
    assert hard["high"] == pytest.approx(0.4788, abs=1e-3)
    assert saved["models"]["b"]["Extreme"] is None  # b never played Extreme


def test_pooling_schedules(tmp_path: Path) -> None:
    """Folders with the same (seed, level) keys collapse to one match per key.

    Args:
        tmp_path: Temporary folder provided by pytest.
    """
    write_fake_report(tmp_path / "s0", {6: 10})
    write_fake_report(tmp_path / "s1", {6: 5})
    data = stats.load_matches(f"{tmp_path / 's0'},{tmp_path / 's1'}")
    assert len(data) == 30


def test_parse_model() -> None:
    """NAME=DIR arguments split correctly and malformed ones are rejected."""
    assert stats.parse_model("a=runs/x,runs/y") == ("a", "runs/x,runs/y")
    for bad in ("runs/x", "=runs/x", "a="):
        with pytest.raises(argparse.ArgumentTypeError):
            stats.parse_model(bad)
