"""Check the README's headline results against the published per-game CSVs.

Points and mean gaps must match exactly (to the README's rounding). The ends of the
ranges come from a separately written bootstrap with its own random draws, so they
may differ from the README's by one half-point step (or 0.5 damage).
"""

from __future__ import annotations

import csv
import gzip
import statistics
from pathlib import Path

import arena_eval_utils as utils
import game_rates
import paired_model_gaps as paired
import play_style
import pytest
import win_rate_ranges

RESULTS = Path(__file__).resolve().parents[2] / "analysis" / "results"
LEVELS = list(utils.BOT_LEVEL_NAMES)


@pytest.fixture(scope="module")
def models() -> dict[str, utils.ModelMatches]:
    """Load the six published bank policies."""
    bank = RESULTS / "checkpoint-bank" / "matches.csv"
    return utils.load_matches_by_model(
        [
            ("imitation", f"{bank}@imitation"),
            ("ppo2048", f"{bank}@ppo2048"),
            ("ppo3072", f"{bank}@ppo3072"),
            ("ppo4096", f"{bank}@ppo4096"),
            ("selfplay256", f"{bank}@selfplay256"),
            ("selfplay512", f"{bank}@selfplay512"),
        ]
    )


@pytest.mark.parametrize(
    ("model", "record", "points"),
    [
        ("imitation", (361, 14, 325), 368.0),
        ("ppo2048", (663, 10, 27), 668.0),
        ("ppo4096", (677, 11, 12), 682.5),
    ],
)
def test_totals(models, model, record, points) -> None:
    """All 700 games load, with the published records and points."""
    result = win_rate_ranges.points_range(models[model], LEVELS, samples=100)
    assert result["games"] == 700 and result["points"] == points
    assert tuple(result["outcomes"].values()) == record


@pytest.mark.parametrize(
    ("baseline", "model", "metric", "expected"),
    [
        ("imitation", "ppo2048", "match_points", (300, 287.5, 312)),
        ("ppo2048", "ppo4096", "match_points", (14.5, 2.5, 26.5)),
        ("ppo2048", "ppo4096", "net_damage", (-4.9, -16.7, 6.7)),
    ],
)
def test_gaps(models, baseline, model, metric, expected) -> None:
    """The paired gaps and their ranges match the README."""
    gaps = paired.gaps_on_same_setups(models[baseline], models[model], LEVELS)
    scale = 700 if metric == "match_points" else 1
    gap, low, high = (gaps[metric][key] * scale for key in ("gap", "low", "high"))
    assert gap == pytest.approx(expected[0], abs=0.05)
    assert low == pytest.approx(expected[1], abs=0.501)
    assert high == pytest.approx(expected[2], abs=0.501)


@pytest.mark.parametrize(
    ("model", "clean", "close", "per_kill"),
    [
        ("imitation", 0.28, 0.16, 169),
        ("ppo2048", 0.60, 0.18, 172),
        ("ppo4096", 0.61, 0.13, 158),
    ],
)
def test_game_rates(models, model, clean, close, per_kill) -> None:
    """The clean-win and close-game rates and damage per kill match section 6."""
    rates = game_rates.game_rates(models[model], LEVELS, samples=100)
    assert rates["clean_win_rate"]["value"] == pytest.approx(clean, abs=0.005)
    assert rates["close_game_rate"]["value"] == pytest.approx(close, abs=0.005)
    assert rates["damage_per_kill"]["value"] == pytest.approx(per_kill, abs=0.5)


@pytest.mark.parametrize(
    ("policy", "self_destructs", "lives_lost", "variety", "pickups"),
    [
        ("w256-h32-entity-s101-4h", 109, 1206, 7.9, 0.47),
        ("ppo2048", 63, 399, 5.4, 0.46),
        ("ppo4096", 103, 342, 5.9, 0.59),
    ],
)
def test_play_style(policy, self_destructs, lives_lost, variety, pickups) -> None:
    """Self-destructs, move variety and pickup rate match section 7."""
    replay = RESULTS / "replay-metrics"
    games = play_style.load_replay_style_games(
        replay / "games.csv.gz", replay / "study-events.csv.gz", "700-game bank", policy
    )
    assert len(games) == 700
    style = play_style.play_style(games, LEVELS, samples=100)
    assert (style["self_destructs"], style["lives_lost"]) == (self_destructs, lives_lost)
    assert style["move_variety"]["value"] == pytest.approx(variety, abs=0.05)
    assert style["weapon_pickup_rate"]["value"] == pytest.approx(pickups, abs=0.005)


def test_ppo4096_decision_time() -> None:
    """Section 6 takes PPO 4,096's decision time from the replay analysis: 8.0 ms."""
    games = Path(__file__).resolve().parents[2] / "analysis/results/replay-metrics"
    with gzip.open(games / "games.csv.gz", "rt", newline="") as stream:
        times = [
            float(row["decision_median_ms"])
            for row in csv.DictReader(stream)
            if row["suite"] == "700-game bank" and row["policy"] == "ppo4096"
        ]
    assert len(times) == 700
    assert statistics.median(times) == pytest.approx(8.0, abs=0.05)
