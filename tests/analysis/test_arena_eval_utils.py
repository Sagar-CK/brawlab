"""Tests for analysis/arena_eval_utils.py: loading games, arguments and saving."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import arena_eval_utils as utils
import numpy as np
import pytest


def rows_of(matches: dict[Any, dict[str, Any]]) -> list[dict[str, Any]]:
    """Copy a model's games to a list of rows."""
    return [dict(match) for match in matches.values()]


def test_load_csv_keeps_both_slots(tmp_path, fake_matches, write_csv) -> None:
    """Both games of a setup survive loading, with typed values."""
    matches = fake_matches([("win", "draw"), ("loss", "win")])
    write_csv(tmp_path / "a.csv", rows_of(matches))
    assert utils.load_arena_matches(str(tmp_path / "a.csv")) == matches


def test_load_csv_selects_arm(tmp_path, fake_matches, write_csv) -> None:
    """@ARM selects one policy; without it the two policies' games clash."""
    path = tmp_path / "a.csv"
    write_csv(
        path,
        [{"arm": "a", **r} for r in rows_of(fake_matches([("win", "win")]))]
        + [{"arm": "b", **r} for r in rows_of(fake_matches([("loss", "loss")]))],
    )
    loaded = utils.load_matches_by_model([("b", f"{path}@b"), ("a", f"{path}@a")])
    assert list(loaded) == ["b", "a"]
    assert {m["outcome"] for m in loaded["b"].values()} == {"loss"}
    with pytest.raises(ValueError, match="duplicate"):
        utils.load_arena_matches(str(path))
    with pytest.raises(ValueError, match="no rows"):
        utils.load_arena_matches(f"{path}@c")
    with pytest.raises(ValueError, match="unique"):
        utils.load_matches_by_model([("a", f"{path}@a"), ("a", f"{path}@b")])


def test_load_rejects_bad_data(tmp_path, fake_matches, write_csv) -> None:
    """Missing slots, slots that disagree and inconsistent points are errors."""
    path = tmp_path / "a.csv"
    rows = rows_of(fake_matches([("win", "win"), ("win", "win")]))
    write_csv(path, rows[:-1])
    with pytest.raises(ValueError, match="slots"):
        utils.load_arena_matches(str(path))
    write_csv(path, rows[:-1] + [{**rows[-1], "seed": 77}])
    with pytest.raises(ValueError, match="differs between slots"):
        utils.load_arena_matches(str(path))
    write_csv(path, [{**row, "match_points": 0.5} for row in rows])
    with pytest.raises(ValueError, match="match_points"):
        utils.load_arena_matches(str(path))
    write_csv(path, [{**row, "outcome": "forfeit"} for row in rows])
    with pytest.raises(ValueError, match="forfeit"):
        utils.load_arena_matches(str(path))


def test_seed_is_optional(tmp_path, fake_matches, write_csv) -> None:
    """Games without a seed load; seeds are compared only when both models have one."""
    rows = rows_of(fake_matches([("win", "loss"), ("draw", "win")]))
    path = tmp_path / "no-seed.csv"
    write_csv(path, [{k: v for k, v in row.items() if k != "seed"} for row in rows])
    without = utils.load_arena_matches(str(path))
    assert {match["seed"] for match in without.values()} == {None}

    with_seed = fake_matches([("win", "loss"), ("draw", "win")])
    assert utils.common_setups([without, with_seed], [6]) == {6: ["s6-000", "s6-001"]}
    other = {key: {**m, "seed": m["seed"] + 5} for key, m in with_seed.items()}
    with pytest.raises(ValueError, match="other seeds"):
        utils.common_setups([with_seed, without, other], [6])


def test_load_report_json(tmp_path, fake_matches) -> None:
    """report.json folders load; a crashed game leaves its setup incomplete."""
    rows = [{**r, "complete": True} for r in rows_of(fake_matches([("win", "loss")]))]
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"matches": rows}))
    assert len(utils.load_arena_matches(str(tmp_path))) == 2
    rows[1]["error"] = "crashed"
    report.write_text(json.dumps({"matches": rows}))
    with pytest.raises(ValueError, match="slots"):
        utils.load_arena_matches(str(tmp_path))


def test_common_setups_requires_identical_setups(fake_matches) -> None:
    """Models with different setups or seeds cannot be compared."""
    two = fake_matches([("win", "win")] * 2)
    assert utils.common_setups([two, two], [6, 7]) == {6: ["s6-000", "s6-001"]}
    with pytest.raises(ValueError, match="same setups"):
        utils.common_setups([two, fake_matches([("win", "win")] * 3)], [6])
    other_seed = {key: {**m, "seed": m["seed"] + 5} for key, m in two.items()}
    with pytest.raises(ValueError, match="other seeds"):
        utils.common_setups([two, other_seed], [6])


def test_setup_values_average_slots_and_count_draws(fake_matches) -> None:
    """A setup's value is the mean of its two games; a draw is half a point."""
    matches = fake_matches([("win", "draw"), ("loss", "loss")])
    setups = utils.setups_by_level(matches, [6])
    values = utils.setup_values(matches, setups, "match_points")
    assert values.tolist() == [0.75, 0.0]


def test_setup_weights_stay_within_level() -> None:
    """Each level keeps its share of the weight in every resample."""
    rng = np.random.default_rng(0)
    weights = utils.draw_setup_weights(rng, {6: ["a", "b", "c"], 7: ["d"]}, 500)
    assert weights.shape == (500, 4)
    assert weights[:, :3].sum(axis=1) == pytest.approx(0.75)
    assert weights[:, 3] == pytest.approx(0.25)
    assert weights[:, 0].std() > 0


def test_range_touching_zero_has_no_noise() -> None:
    """Floating-point noise around 0 does not survive in a range."""
    assert utils.percentile_range(np.full(10, -1e-17)) == (0.0, 0.0)


def test_bot_level_groups() -> None:
    """Each level is its own group, then all levels pooled."""
    assert utils.bot_level_groups({6: "Hard", 8: "Chosen"}) == [
        ("Hard", [6]),
        ("Chosen", [8]),
        ("All levels", [6, 8]),
    ]


def test_parse_model_argument() -> None:
    """NAME=DIR arguments split correctly and malformed ones are rejected."""
    assert utils.parse_model_argument("a=runs/x,runs/y") == (
        "a",
        "runs/x,runs/y",
    )
    for bad_argument in ("runs/x", "=runs/x", "a="):
        with pytest.raises(argparse.ArgumentTypeError):
            utils.parse_model_argument(bad_argument)


def test_command_line_arguments() -> None:
    """The shared model and --out arguments parse as the scripts expect."""
    parser = argparse.ArgumentParser()
    utils.add_models_argument(parser, "models to show")
    utils.add_out_argument(parser)
    args = parser.parse_args(["a=runs/a", "b=runs/b1,runs/b2", "--out", "x.json"])
    assert args.models == [("a", "runs/a"), ("b", "runs/b1,runs/b2")]
    assert args.out == Path("x.json")


def test_save_json_creates_folders(tmp_path: Path) -> None:
    """save_json writes readable JSON and creates missing parent folders.

    Args:
        tmp_path: Temporary folder provided by pytest.
    """
    out_path = tmp_path / "nested" / "deeper" / "results.json"
    utils.save_json({"x": [1, 2]}, out_path)
    assert json.loads(out_path.read_text()) == {"x": [1, 2]}


def test_baseline_model_pairs() -> None:
    """Default compares each model to the first; all_pairs compares every pair."""
    pairs = utils.baseline_model_pairs
    models = ["a", "b", "c"]
    assert pairs(models, all_pairs=False) == [("a", "b"), ("a", "c")]
    assert pairs(models, all_pairs=True) == [("a", "b"), ("a", "c"), ("b", "c")]
    assert pairs(["a"], all_pairs=True) == []


def test_format_gap_cell() -> None:
    """Points print as a total over all games, other metrics per game."""
    gap = {"gap": 0.5, "low": 0.25, "high": 0.75, "significant": True}
    assert utils.format_gap_cell("match_points", gap, 10) == "+5.0 [+2.5, +7.5]* "
    gap["significant"] = False
    assert utils.format_gap_cell("stock_margin", gap, 10) == "+0.50 [+0.25, +0.75]  "
    gap["significant_holm"] = True
    assert utils.format_gap_cell("stock_margin", gap, 10).endswith("]**")
