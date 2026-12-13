"""Checks for the public replay tables and the historical/future scoring contract."""
import csv
import gzip
from collections import Counter
from pathlib import Path

import pytest

from analysis.replay_archive import OUT, PARENT, PPO_DEV, record, summarize
from brawl_lab.replay_metrics import fight_metrics, stock_outcome


@pytest.mark.parametrize("outcome,kos,deaths,clean,close", [
    ("win", 3, 0, 1, 0), ("win", 1, 0, 1, 1), ("win", 3, 2, 0, 1),
    ("loss", 0, 3, 0, 0), ("loss", 2, 3, 0, 1), ("draw", 0, 0, 0, 1),
])
def test_stock_measures(outcome, kos, deaths, clean, close):
    assert fight_metrics(outcome, kos, deaths, 300, 325) == {
        "net_damage": -25, "stock_margin": kos-deaths, "close_game": close, "clean_win": clean,
    }


def test_terminal_elimination_and_timeout():
    assert stock_outcome(False, True, 2, 2) == "win"
    assert stock_outcome(True, False, 2, 2) == "loss"
    assert stock_outcome(False, False, 1, 0) == "win"
    assert stock_outcome(False, False, 1, 1) == "draw"


def test_missing_timing_is_excluded_only_from_timing():
    game = dict(file="a", outcome="win", level=5, damage_dealt=1, damage_taken=2,
                stocks_taken=1, stocks_lost=0, stage="A", seconds=1)
    rows = [record("a", game, "fixture", "parent"),
            record("b", dict(game, policy_ms_median=2.5), "fixture", "parent")]
    s = summarize(rows)
    assert (s["games"], s["wins"], s["clean_win"], s["close_game"]) == (2, 2, 1, 1)
    assert (s["decision_median_ms_n"], s["decision_median_ms"], s["decision_p95_ms_n"]) == (1, 2.5, 0)


@pytest.fixture(scope="module")
def games():
    with gzip.open(OUT / "games.csv.gz", "rt") as f:
        return list(csv.DictReader(f))


def test_training_coverage(games):
    assert len({r["recording"] for r in games}) == len(games) == 12268
    training = Counter((r["policy"], int(r["round"])) for r in games if r["phase"] == "training")
    assert training == {(policy, n): 8 for policy, rounds in [("PPO", 512), ("selfplay", 64)]
                        for n in range(1, rounds+1)}
    assert set(r["opponent"] for r in games if r["suite"] == "fresh duel 512") == {"selfplay256"}
    assert set(r["opponent"] for r in games if r["suite"] == "fresh duel 256") == {"ppo4096"}


def test_archived_games_reproduce_published_fixtures(games):
    lookup = {(r["suite"], r["policy"], r["setup_id"], r["slot"]): r for r in games if r["phase"] == "evaluation"}
    assert len(lookup) == 7660
    root = Path(__file__).resolve().parents[2]
    checks = [
        (root / "analysis/results/checkpoint-bank/matches.csv", "700-game bank", {"imitation", "ppo2048", "ppo4096"}),
        (root / "figures/data/chosen-followup.csv", "fresh Chosen", None),
        (root / "figures/data/ppo-development.csv", "development", None),
    ]
    for path, suite, arms in checks:
        with path.open() as f:
            for old in csv.DictReader(f):
                if "training_games" in old:
                    n = int(old["training_games"])
                    arm = f"ppo{n}" if n else PARENT
                else:
                    arm = old.get("arm", "ppo4096")
                    if arms is not None and arm not in arms:
                        continue
                    arm = PARENT if arm == "imitation" else arm
                new = lookup[suite, arm, old["setup_id"], old["policy_slot"]]
                assert old["outcome"] == new["outcome"]
                for field in ("match_points", "seconds", "stocks_taken", "stocks_lost", "damage_dealt", "damage_taken"):
                    assert float(old[field]) == pytest.approx(float(new[field]), abs=1e-6)


def test_endpoints_share_the_development_schedule(games):
    dev = {p: {(r["setup_id"], r["slot"], r["seed"], r["stage"]) for r in games
               if r["suite"] == "development" and r["policy"] == p}
           for p in [PARENT, *(f"ppo{n}" for n in PPO_DEV), "selfplay256", "selfplay512"]}
    assert len(dev[PARENT]) == 70
    assert all(f == dev[PARENT] for f in dev.values())


def test_demonstration_denominators():
    with gzip.open(OUT / "demonstrations.csv.gz", "rt") as f:
        rows = list(csv.DictReader(f))
    distinct = {r["recording"] for r in rows}
    assert len(distinct) == 32417
    assert len({(r["recording"], r["policy_slot"]) for r in rows}) == len(rows) == 37890
    assert all(r["decision_median_ms"] == "" for r in rows)
    with (OUT / "demonstration-summary.csv").open() as f:
        overall = next(csv.DictReader(f))
    assert int(overall["recordings"]) == len(distinct)
    assert int(overall["wins"]) == sum(r["outcome"] == "win" for r in rows)
