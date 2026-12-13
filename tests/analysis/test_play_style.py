"""Tests for analysis/play_style.py: self-destructs, move variety, weapon pickups."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import play_style
import pytest


def rows(arm: str, level: int, setups: int, **counts: int) -> list[dict[str, Any]]:
    """Build skills or fights rows: every game of every setup gets the same counts."""
    return [
        {
            "games": arm,
            "setup_id": f"s{level}-{index:03d}",
            "policy_slot": slot,
            "level": level,
            **counts,
        }
        for index in range(setups)
        for slot in (0, 1)
    ]


def skills_rows(arm: str, level: int, setups: int, **counts: int) -> list[dict]:
    """Skills rows with every attack type and life count set to 0 unless given."""
    base = dict.fromkeys(play_style.ATTACK_TYPES + play_style.SKILLS_COUNTS, 0)
    return rows(arm, level, setups, **{**base, **counts})


def fights_rows(arm: str, level: int, setups: int, **counts: int) -> list[dict]:
    """Fights rows with weapon counts set to 0 unless given."""
    base = dict.fromkeys(play_style.FIGHTS_COUNTS, 0)
    return rows(arm, level, setups, **{**base, **counts})


@pytest.fixture
def files(tmp_path, write_csv):
    """Write a skills and a fights file for two arms at the Hard level."""
    skills, fights = tmp_path / "skills.csv", tmp_path / "fights.csv"
    write_csv(
        skills,
        skills_rows("0", 6, 4, self_destructs=1, lives_lost=4, neutral_light=5)
        + skills_rows("8", 6, 4, lives_lost=2, neutral_light=3, side_light=3),
    )
    write_csv(
        fights,
        fights_rows("0", 6, 4, weapon_visits=4, weapon_pickups=1)
        + fights_rows("8", 6, 4),
    )
    return skills, fights


def test_load_and_compute(files) -> None:
    """Counts load per arm and give the expected shares and effective moves."""
    skills, fights = files
    imitation = play_style.load_style_games(skills, fights, "0")
    assert len(imitation) == 8
    style = play_style.play_style(imitation, [6], samples=200)
    assert style["games"] == 8
    assert (style["self_destructs"], style["lives_lost"]) == (8, 32)
    assert style["self_destruct_share"]["value"] == pytest.approx(0.25)
    assert style["self_destructs_per_game"]["value"] == pytest.approx(1.0)
    assert style["weapon_pickup_rate"]["value"] == pytest.approx(0.25)
    # Only one attack type is used: one effective move.
    assert style["move_variety"]["value"] == pytest.approx(1.0)
    assert play_style.play_style(imitation, [7]) is None

    ppo = play_style.play_style(
        play_style.load_style_games(skills, fights, "8"), [6], samples=200
    )
    assert ppo["self_destruct_share"]["value"] == 0.0
    # Two attack types used equally: two effective moves.
    assert ppo["move_variety"]["value"] == pytest.approx(2.0)
    assert ppo["attack_shares"]["side_light"] == pytest.approx(0.5)
    # No weapon visits, so the pickup rate is undefined.
    assert ppo["weapon_pickup_rate"] is None


def test_effective_moves() -> None:
    """Equal use of k types gives k; no attacks gives NaN."""
    assert play_style.effective_moves(np.ones(10)) == pytest.approx(10)
    assert math.isnan(play_style.effective_moves(np.zeros(10)))


def test_files_must_hold_the_same_games(tmp_path, write_csv) -> None:
    """A game in only one of the two files is an error."""
    skills, fights = tmp_path / "skills.csv", tmp_path / "fights.csv"
    write_csv(skills, skills_rows("0", 6, 2))
    write_csv(fights, fights_rows("0", 6, 1))
    with pytest.raises(ValueError, match="different games"):
        play_style.load_style_games(skills, fights, "0")


def test_table_and_json(tmp_path, files) -> None:
    """The tables show every section; the JSON holds the same numbers."""
    skills, fights = files
    models = {"imitation": play_style.load_style_games(skills, fights, "0")}
    style = play_style.style_by_level(models, {6: "Hard", 7: "Extreme"}, samples=100)
    lines = play_style.style_table_lines(style)
    for _, title in play_style.SECTIONS:
        assert title in lines
    assert lines[2].split() == ["Hard", "25%", "[25-25]", "(8/32)"]
    assert lines[3].split() == ["Extreme", "-"]
    out_path = tmp_path / "style.json"
    play_style.save_style_json(style, out_path)
    saved = json.loads(out_path.read_text())
    assert saved["models"]["imitation"]["Hard"]["lives_lost"] == 32
