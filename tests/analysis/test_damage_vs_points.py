"""Tests for analysis/damage_vs_points.py: changes, agreement and both-won games."""

from __future__ import annotations

import damage_vs_points as dvp
import pytest

WINS = [("win", "win")]
LOSSES = [("loss", "loss")]


def edited(matches, **fields):
    """Copy a model's games with some fields replaced in every game."""
    return {key: {**match, **fields} for key, match in matches.items()}


def test_direction() -> None:
    """Directions follow the sign, ignoring floating-point noise."""
    assert [dvp.direction(d) for d in (2.0, 1e-12, -2.0)] == ["up", "same", "down"]


def test_shorter_games_lower_damage_but_not_rate(fake_matches) -> None:
    """Half the damage in half the time changes the totals and not the rates."""
    base = edited(
        fake_matches(WINS * 10), damage_dealt=200.0, damage_taken=100.0, seconds=120.0
    )
    new = edited(base, damage_dealt=100.0, damage_taken=50.0, seconds=60.0)
    changes = dvp.pair_report(base, new, [6], samples=200)["changes"]
    assert changes["damage_dealt"]["change"] == pytest.approx(-100)
    assert changes["net_damage"]["change"] == pytest.approx(-50)
    assert changes["seconds"]["significant"]
    assert changes["dealt_per_minute"]["baseline"] == pytest.approx(100)
    assert changes["dealt_per_minute"]["change"] == pytest.approx(0)
    assert not changes["dealt_per_minute"]["significant"]


def test_rate_is_total_damage_over_total_time(fake_matches) -> None:
    """Long games count for more than in an average of per-game rates."""
    base = edited(fake_matches(WINS), damage_dealt=100.0, seconds=60.0)
    base["s6-000", 1]["seconds"] = 180.0
    changes = dvp.pair_report(base, base, [6], samples=50)["changes"]
    assert changes["dealt_per_minute"]["baseline"] == pytest.approx(50)


def test_agreement_counts_and_opposites(fake_matches) -> None:
    """Every matched game is counted once and opposite moves are listed."""
    base = fake_matches(LOSSES * 2 + WINS)
    new = fake_matches(WINS * 3)
    # One new win comes with less net damage than the loss it replaces (-100).
    new["s6-000", 1].update(damage_dealt=0.0, damage_taken=150.0)
    report = dvp.pair_report(base, new, [6], samples=50)
    assert report["games"] == 6
    assert report["agreement"]["up"] == {"up": 3, "same": 0, "down": 1}
    assert report["agreement"]["same"] == {"up": 0, "same": 2, "down": 0}
    [game] = report["opposite_games"]
    assert (game["setup_id"], game["policy_slot"]) == ("s6-000", 1)
    assert game["match_points_change"] == 1 and game["net_damage_change"] == -50


def test_both_won_and_caps(fake_matches) -> None:
    """Only games both models won are averaged; capped games are counted."""
    base = edited(fake_matches(WINS + LOSSES), seconds=480.016)
    new = edited(fake_matches(WINS * 2), seconds=100.0)
    report = dvp.pair_report(base, new, [6], samples=50)
    assert report["capped"] == {"baseline": 4, "model": 0}
    assert report["both_won"]["games"] == report["both_won"]["model_faster"] == 2
    assert report["both_won"]["mean_changes"]["seconds"] == pytest.approx(-380.016)
    none = dvp.pair_report(base, fake_matches(LOSSES * 2), [6], samples=50)
    assert none["both_won"]["mean_changes"] is None
    assert "Both won: 0 games" in dvp.report_lines("a", "b", none)[-1]


def test_unplayed_level_and_bad_length(fake_matches) -> None:
    """Unplayed levels give None and impossible game lengths are an error."""
    base = fake_matches(WINS)
    assert dvp.pair_report(base, base, [7]) is None
    with pytest.raises(ValueError, match="above 0"):
        dvp.pair_report(base, edited(base, seconds=0.0), [6])


def test_report_lines(fake_matches) -> None:
    """The printed report has every section."""
    base, new = fake_matches(LOSSES * 5), fake_matches(WINS * 5)
    report = dvp.pair_report(base, new, [6], samples=200)
    text = "\n".join(dvp.report_lines("base", "new", report))
    assert "new vs base (10 games each" in text
    assert "+200.0 [+200.0, +200.0]*" in text  # net damage -100 -> +100
    assert all(title in text for title in dvp.CHANGE_TITLES.values())
    assert "points up" in text
