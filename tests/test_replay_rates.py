import json

import pytest

from analysis.replay_rates import OUT, PARENT, ROOT, groups, joined, summary


@pytest.fixture(scope="module")
def study():
    return groups(joined(OUT, "study"))


@pytest.mark.parametrize(
    "folder,suite",
    [
        ("bank", "700-game bank"),
        ("ppo-checkpoints", "development"),
        ("chosen", "fresh Chosen"),
    ],
)
def test_matches_rohits_published_rates(study, folder, suite):
    folder = ROOT / "analysis/results/data" / folder
    for filename in ("game_rates.json", "play_style.json"):
        if not (folder / filename).exists():
            continue
        models = json.loads((folder / filename).read_text())["models"]
        for arm, bots in models.items():
            policy = PARENT if arm == "imitation" else arm
            for name, baseline in bots.items():
                if not baseline:
                    continue
                group, label = (
                    ("all", "All") if name == "All levels" else ("opponent", name)
                )
                actual = summary(study["evaluation", suite, policy, group, label])
                assert actual["games"] == baseline["games"]
                for key in (
                    "clean_win_rate",
                    "close_game_rate",
                    "time_limit_rate",
                    "damage_per_kill",
                    "slot_gap",
                    "decision_ms",
                    "self_destruct_share",
                    "self_destructs_per_game",
                    "weapon_pickup_rate",
                    "move_variety",
                ):
                    expected = baseline.get(key)
                    if expected is None:
                        continue  # Some of the original CSV exports omit timings available in raw games.
                    value = (
                        expected["value"] if isinstance(expected, dict) else expected
                    )
                    column = {
                        "clean_win_rate": "clean_win",
                        "close_game_rate": "close_game",
                    }.get(key, key)
                    assert actual[column] == pytest.approx(value), (
                        suite,
                        policy,
                        name,
                        key,
                    )


def test_frozen_selfplay_endpoints(study):
    expected = {
        "development": [(69, 0, 1), (67, 0, 3)],
        "platform Dummy": [(16, 4, 0)] * 2,
        "transfer Chosen": [(20, 0, 0)] * 2,
    }
    for i, n in enumerate([256, 512]):
        policy = f"selfplay{n}"
        for suite, scores in {
            **expected,
            f"fresh duel {n}": [(66, 0, 34), (61, 0, 39)],
        }.items():
            rates = summary(study["evaluation", suite, policy, "all", "All"])
            assert tuple(rates[k] for k in ("wins", "draws", "losses")) == scores[i]
            assert (
                rates["games"]
                == rates["move_games"]
                == rates["weapon_games"]
                == rates["sd_games"]
            )
        assert ("evaluation", "700-game bank", policy, "all", "All") not in study
