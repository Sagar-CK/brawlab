"""Synthetic inputs only: the input edit, its eligibility rule and the resampling of setups."""
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "experiments/interpretability-20261203"), str(ROOT / "docs/figures/interpretability-20261203")]
edits = importlib.import_module("edits")
review = importlib.import_module("review")

FLOOR = [(100.0, 0.0, 2000.0)]  # height, left, right


def recording(ticks=40):
    rng = np.random.default_rng(0)
    obs = {"ff": rng.uniform(.5, 2, (ticks, 2, 13)).astype(np.float16),
           "pwf": rng.uniform(.5, 2, (ticks, 2, 4, 5)).astype(np.float16),
           "pwc": np.zeros((ticks, 2, 4, 3), np.uint8), "mask": rng.integers(0, 1024, (ticks, 2)).astype(np.int16),
           "static": np.array([1, 2, 3, 4])}
    obs["ff"][..., 0] = 1  # both fighters present
    obs["pwc"][5:, 1, 0, 0] = 1  # an opponent hitbox that appears partway through
    obs["pwc"][:, 0, 1, 0] = 1  # one of the policy fighter's own
    return obs


def test_edit_moves_only_the_opponent_and_its_active_hitboxes():
    obs, t = recording(), 39
    kept = {name: value.copy() for name, value in obs.items()}
    out = edits.edited(obs, t, 250.0)
    before = {name: value[t - 31:t + 1].astype(np.float32) for name, value in obs.items() if name != "static"}
    fighters = out["ff"].astype(np.float32) - before["ff"]
    assert np.allclose(fighters[:, 1, 1], .25, atol=2e-3)
    assert not fighters[:, 0].any() and not np.delete(fighters[:, 1], 1, -1).any()
    hitboxes = out["pwf"].astype(np.float32) - before["pwf"]
    active = obs["pwc"][t - 31:t + 1, 1, :, 0] > 0
    assert np.allclose(hitboxes[:, 1][active][:, [0, 2]], .25, atol=2e-3)
    assert not hitboxes[:, 1][active][:, [1, 3, 4]].any()
    assert not hitboxes[:, 1][~active].any() and not hitboxes[:, 0].any()
    assert np.array_equal(out["mask"], obs["mask"][t - 31:t + 1])
    assert all(np.array_equal(obs[name], kept[name]) for name in obs)  # the recording itself is untouched
    same = edits.edited(obs, t, 0.0)
    assert all(np.array_equal(same[name], obs[name][t - 31:t + 1]) for name in before)


def game(own_x, opponent_x, ticks=400, **changes):
    shape = (ticks, 2)
    state = dict(alive=np.ones(shape, bool), airborne=np.zeros(shape), x=np.tile([own_x, opponent_x], (ticks, 1)),
                 y=np.full(shape, 99.0), in_move=np.zeros(shape), dodging=np.zeros(shape), stun_state=np.zeros(shape),
                 mask=np.zeros(shape, np.int64))
    for name, (rows, column, value) in changes.items():
        state[name][rows, column] = value
    return SimpleNamespace(**state)


def test_moments_need_room_for_every_placement_on_the_recorded_side():
    ticks, shifts = edits.moments(game(1000.0, 1300.0), FLOOR)
    assert list(ticks) == [31, 156, 281]  # one per two seconds, once a full history exists
    assert np.allclose(shifts[0], np.array(edits.TARGETS) - 300)
    left, shifts = edits.moments(game(1000.0, 900.0), FLOOR)
    assert len(left) == 3 and np.allclose(shifts[0], 100 - np.array(edits.TARGETS))
    assert not len(edits.moments(game(1500.0, 1600.0), FLOOR)[0])  # 800 units to the right leaves the floor
    assert not len(edits.moments(game(1000.0, 1300.0, mask=(slice(None), 0, 1 << 4)), FLOOR)[0])  # Jump is held
    assert not len(edits.moments(game(1000.0, 1300.0, airborne=(slice(None), 1, 1.0)), FLOOR)[0])


def test_supported_reads_a_grounded_fighter_one_unit_above_its_floor():
    x, y = np.array([0.0, 2000.0, 2001.0, 500.0]), np.array([99.0, 99.0, 99.0, 60.0])
    assert edits.supported(x, y, FLOOR).tolist() == [True, True, False, False]


def test_setups_are_resampled_inside_their_own_difficulty():
    setups = ["bank-1-00", "bank-1-01", "bank-1-02", "bank-8-00", "bank-8-01"]
    picks = review.draws(setups, np.random.default_rng(0))
    assert picks.shape == (review.RESAMPLES, 5)
    assert set(picks[:, :3].ravel()) == {0, 1, 2} and set(picks[:, 3:].ravel()) == {3, 4}
