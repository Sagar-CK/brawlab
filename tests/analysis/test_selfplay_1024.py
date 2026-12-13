"""Check the self-play comparisons against the per-game results."""

import csv
import hashlib
import json
import runpy

import pytest

from analysis.selfplay_1024 import RESULTS, compare, read_scores, report

EXPERIMENTS = RESULTS.parents[1] / "experiments"
SCHEDULE = EXPERIMENTS / "selfplay-1024/schedule.json"


def test_training_continues_from_512_and_switches_opponent_at_768():
    plan = json.loads(SCHEDULE.read_bytes())
    history = json.loads((RESULTS / "selfplay-1024/training-audit.json").read_bytes())
    assert len(history) == len(plan["rounds"]) == 64
    step = 81_212
    for i, (row, games) in enumerate(zip(history, plan["rounds"], strict=True), 65):
        training = row["training"]
        assert row["round"] == training["round"] == i
        assert len(games) == training["games"] == len(training["returns"]) == 8
        assert training["actions"] == training["applied_controls_per_player"] > 0
        assert row["opponent"] == (plan["parent"] if i <= 96 else history[31]["learner"])
        assert row["step"] > step
        step = row["step"]
    assert (history[31]["step"], history[-1]["step"]) == (82_980, 84_720)


def test_extension_scores_match_frozen_schedules():
    plan = json.loads(SCHEDULE.read_bytes())
    evaluator = runpy.run_path(str(EXPERIMENTS / "final-test-20261130/evaluate.py"))
    bank = evaluator["schedule"](EXPERIMENTS / "size-pilot-20261115/final-bank.json")
    assert hashlib.sha256((json.dumps(bank, indent=2) + "\n").encode()).hexdigest() == plan["bank_schedule"]
    scores = read_scores()
    used = {game["seed"] for batch in plan["rounds"] for game in batch}
    assert len(used) == 256
    for games, arms in (
        (plan["duel"], ("duel",)),
        (plan["anchor"], ("anchor-sp512", "anchor-sp1024")),
        (bank, ("selfplay1024",)),
    ):
        seeds = {game["seed"] for game in games}
        assert len(seeds) * 2 == len(games) and used.isdisjoint(seeds)
        used.update(seeds)
        for arm in arms:
            assert len(scores[arm]) == len(games)
            for game in games:
                slot = game["policy_slot"]
                fixture, _ = scores[arm][game["setup_id"], slot]
                assert fixture == (str(game["opponent_level"]), str(game["seed"]), game["stage"],
                                   game["legends"][slot], game["legends"][1 - slot])


def test_extension_results():
    expected = json.loads((RESULTS / "selfplay-1024/review.json").read_bytes())
    actual = report()
    assert actual["bootstrap_samples"] == 50_000
    for case, baseline, endpoint in (
        ("against_selfplay512", None, 73.5),
        ("against_ppo4096", 82, 83.5),
        ("against_bots", 684, 681),
    ):
        result = actual[case]
        assert result["later"]["match_points"] == endpoint
        if baseline is not None:
            assert result["earlier"]["match_points"] == baseline
        for key, values in result.items():
            if key in ("score", "change"):
                for metric, interval in values.items():
                    assert interval == pytest.approx(expected[case][key][metric])
            else:
                assert values == pytest.approx(expected[case][key])


def test_comparison_rejects_different_fixtures():
    scores = read_scores()
    earlier, later = scores["anchor-sp512"], scores["anchor-sp1024"]
    key = next(iter(earlier))
    earlier[key] = earlier[next(k for k in earlier if k[0] != key[0])]
    with pytest.raises(ValueError, match="Unmatched game"):
        compare(later, earlier)
    del earlier[key]
    with pytest.raises(ValueError, match="Different setups"):
        compare(later, earlier)


def test_imitation_validation_counts():
    with (RESULTS / "imitation-validation.csv").open() as stream:
        counts = list(csv.DictReader(stream))
    assert [int(row["hours"]) for row in counts] == [4, 6, 8]
    for row, accuracy in zip(counts, (48.3, 47.9, 48.6), strict=True):
        total, changed = int(row["validation_ticks"]), int(row["changed_ticks"])
        assert (total, changed) == (57_128, 8_105)
        assert int(row["repeat_correct"]) == total - changed
        assert round(100 * int(row["correct_on_changes"]) / changed, 1) == accuracy
