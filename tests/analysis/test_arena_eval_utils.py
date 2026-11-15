"""Tests for analysis/arena_eval_utils.py: loading reports, arguments and saving."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import arena_eval_utils
import pytest


def test_load_arena_matches_skips_unfinished(
    tmp_path: Path, write_fake_report: Callable[..., None]
) -> None:
    """Crashed and unfinished matches are left out.

    Args:
        tmp_path: Temporary folder provided by pytest.
        write_fake_report: Fixture that writes a fake arena report.json.
    """
    write_fake_report(tmp_path / "a", {6: 9, 7: 6})
    matches = arena_eval_utils.load_arena_matches(str(tmp_path / "a"))
    assert len(matches) == 60
    assert (999, 6) not in matches and (998, 6) not in matches


def test_load_arena_matches_pools_folders(
    tmp_path: Path, write_fake_report: Callable[..., None]
) -> None:
    """Folders with the same (seed, level) keys collapse to one match per key.

    Args:
        tmp_path: Temporary folder provided by pytest.
        write_fake_report: Fixture that writes a fake arena report.json.
    """
    write_fake_report(tmp_path / "s0", {6: 10})
    write_fake_report(tmp_path / "s1", {6: 5})
    matches = arena_eval_utils.load_arena_matches(
        f"{tmp_path / 's0'},{tmp_path / 's1'}"
    )
    assert len(matches) == 30
    # The later folder wins: in s1 only seeds 0-4 are wins.
    assert matches[(7, 6)]["outcome"] == "loss"


def test_load_matches_by_model_keeps_order(
    tmp_path: Path, write_fake_report: Callable[..., None]
) -> None:
    """Every model is loaded, in the order given.

    Args:
        tmp_path: Temporary folder provided by pytest.
        write_fake_report: Fixture that writes a fake arena report.json.
    """
    write_fake_report(tmp_path / "a", {6: 1})
    write_fake_report(tmp_path / "b", {6: 2})
    matches_by_model = arena_eval_utils.load_matches_by_model(
        [("b", str(tmp_path / "b")), ("a", str(tmp_path / "a"))]
    )
    assert list(matches_by_model) == ["b", "a"]


def test_bot_level_groups() -> None:
    """Each level is its own group, then all levels pooled."""
    assert arena_eval_utils.bot_level_groups({6: "Hard", 8: "Chosen"}) == [
        ("Hard", [6]),
        ("Chosen", [8]),
        ("All levels", [6, 8]),
    ]


def test_parse_model_argument() -> None:
    """NAME=DIR arguments split correctly and malformed ones are rejected."""
    assert arena_eval_utils.parse_model_argument("a=runs/x,runs/y") == (
        "a",
        "runs/x,runs/y",
    )
    for bad_argument in ("runs/x", "=runs/x", "a="):
        with pytest.raises(argparse.ArgumentTypeError):
            arena_eval_utils.parse_model_argument(bad_argument)


def test_command_line_arguments() -> None:
    """The shared model and --out arguments parse as the scripts expect."""
    parser = argparse.ArgumentParser()
    arena_eval_utils.add_models_argument(parser, "models to show")
    arena_eval_utils.add_out_argument(parser)
    args = parser.parse_args(["a=runs/a", "b=runs/b1,runs/b2", "--out", "x.json"])
    assert args.models == [("a", "runs/a"), ("b", "runs/b1,runs/b2")]
    assert args.out == Path("x.json")


def test_save_json_creates_folders(tmp_path: Path) -> None:
    """save_json writes readable JSON and creates missing parent folders.

    Args:
        tmp_path: Temporary folder provided by pytest.
    """
    out_path = tmp_path / "nested" / "deeper" / "results.json"
    arena_eval_utils.save_json({"x": [1, 2]}, out_path)
    assert json.loads(out_path.read_text()) == {"x": [1, 2]}


def test_baseline_model_pairs() -> None:
    """Default compares each model to the first; all_pairs compares every pair."""
    pairs = arena_eval_utils.baseline_model_pairs
    models = ["a", "b", "c"]
    assert pairs(models, all_pairs=False) == [("a", "b"), ("a", "c")]
    assert pairs(models, all_pairs=True) == [("a", "b"), ("a", "c"), ("b", "c")]
    assert pairs(["a"], all_pairs=True) == []


def test_format_gap_cell() -> None:
    """Gaps print in each metric's units, with a * only when significant."""
    gap = {"gap": 0.04, "low": -0.01, "high": 0.09, "significant": False}
    assert arena_eval_utils.format_gap_cell("win_rate", gap) == "+4 pts [-1, +9] "
    gap = {"gap": 0.25, "low": 0.1, "high": 0.4, "significant": True}
    assert arena_eval_utils.format_gap_cell("lives_taken", gap) == (
        "+0.25 [+0.10, +0.40]*"
    )
