"""Synthetic inputs only: the input edit, its eligibility rule, the sequence counts and the resampling of setups."""
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "experiments/interpretability-20261203"), str(ROOT / "docs/figures/interpretability-20261203")]
edits = importlib.import_module("edits")
review = importlib.import_module("review")
skills = importlib.import_module("skills")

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


def test_attack_types_follow_the_names_the_game_gives_its_moves():
    names = {"SwordNeutral": "neutral_light", "AxeSide": "side_light", "BaseDown": "down_light", "BowAir": "neutral_air",
             "SwordAirSide": "side_air", "LanceAirDown": "down_air", "SpearAirUpHeavy": "recovery",
             "HammerGroundPound": "ground_pound", "BowSmashNeutralSamurai": "signature", "ChargeThrow": "other",
             "SwordNeutralSecond": "other", None: "other"}
    assert {name: skills.attack_type(name) for name in names} == names


def fight():
    """The policy lands two attacks 35 ticks apart, the second on an opponent off the stage, who then loses the
    life. After the respawn it dodges an attack and lands a third of its own."""
    ticks, light = 300, 1 << 7

    def zeros():
        return np.zeros((ticks, 2))

    game = SimpleNamespace(ticks=ticks, alive=np.ones((ticks, 2), bool), in_move=zeros(), mask=np.zeros((ticks, 2), np.int64),
                           move_id=zeros(), hit_taken_at=zeros(), damage=zeros(), airborne=zeros(), dodging=zeros(),
                           dodge_invuln_ms=zeros(), stun_state=zeros(), x=np.tile([1000.0, 1100.0], (ticks, 1)),
                           y=np.full((ticks, 2), 99.0), fixed=lambda plat_id: True,
                           report={"power_names": {"1": "SwordNeutral", "2": "SwordAirSide", "3": "SwordSide"}})
    for who, first, last, move, hit, damage in ((0, 10, 20, 1, 15, 10), (0, 45, 55, 2, 50, 12), (1, 200, 220, 3, None, 0),
                                                (0, 236, 246, 1, 240, 8)):
        game.in_move[first:last + 1, who], game.mask[first, who], game.move_id[first:last + 1, who] = 1, light, move
        if hit:
            game.hit_taken_at[hit:, 1 - who], game.damage[hit:, 1 - who] = hit, game.damage[hit - 1, 1 - who] + damage
    game.airborne[49:101, 1], game.x[49:101, 1] = 1, 2300.0  # past the right end of the floor
    game.alive[101:150, 1], game.damage[101:240, 1], game.damage[240:, 1] = False, 0, 8  # damage restarts with the life
    game.dodge_invuln_ms[205:211, 0], game.dodging[205:215, 0] = 100, 1
    game.in_play = game.alive.copy()
    return game, {"collisions": [dict(x1=0.0, x2=2000.0, y1=100.0, y2=100.0, type="HardCollision")]}


def test_sequences_are_counted_from_one_fight():
    counts, pairs, finishers = skills.measure(*fight())
    assert (counts["neutral_light"], counts["neutral_light_landed"], counts["side_air_landed"]) == (2, 2, 1)
    assert (counts["follow_ups_30"], counts["follow_ups_40"], counts["strings_of_3"]) == (0, 1, 0)
    assert pairs == {("neutral_light", "side_air"): 1} and finishers == {"side_air": 1}
    assert counts["damage"] == 30
    assert (counts["off_stage_hits"], counts["launches"], counts["launches_follow_up"], counts["launches_off_stage"]) == (1, 1, 1, 1)
    assert (counts["opponent_knocked_trips"], counts["opponent_knocked_trips_lost"]) == (1, 1)
    assert (counts["threats"], counts["threats_hit"], counts["threats_dodged"], counts["threats_answered"]) == (1, 0, 1, 1)
    assert 0 < counts["threats_answered_by_chance"] < 1 and counts["dodges"] == 1
    assert counts["knocked_trips"] == counts["own_trips"] == 0


def test_a_string_ends_at_a_hit_taken_or_a_long_gap():
    landed = [dict(hits=np.array(hits)) for hits in ([10, 14], [40], [100], [120])]

    def lengths(breaks, window=40):
        return [len(string) for string in skills.strings(landed, np.array(breaks), window)]

    assert lengths([]) == [2, 2]  # 26 ticks, then 60, then 20
    assert lengths([110]) == [2, 1, 1] and lengths([], 60) == [4] and lengths([], 20) == [1, 1, 2]


def test_a_trip_below_the_stage_is_lost_where_it_ends():
    game, geometry = fight()
    game.airborne[30:60, 0], game.x[30:60, 0], game.y[40:60, 0] = 1, -200.0, 400.0
    game.hit_taken_at[25:, 0] = 25
    back = skills.trips(game, geometry)
    assert back == [dict(start=30, stop=60, lost=False, knocked=True, below=True, fell=False)]
    game.in_play[60:90, 0] = False
    assert skills.trips(game, geometry)[0] | dict(lost=True, fell=True) == skills.trips(game, geometry)[0]
