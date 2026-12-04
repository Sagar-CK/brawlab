"""Count what the policy's fighter did in each archived game, from the recorded game state.

All measures describe the policy's fighter in games it actually played. A fighter is alive
from the tick it leaves the respawn platform until it loses the life, which includes the
ticks a grab attack holds it.

attack         the fighter enters a move while both fighters are alive and neither is held,
               with Light or Heavy held on that tick or one of the six before it
landed         the opponent registers a hit between that tick and one tick after the move ends
near           the fighters are within 300 units when the move starts
airborne       the game's own airborne flag, over ticks with the fighter alive
hit taken      the fighter registers a hit, classed by its airborne flag one tick earlier
excursion      a continuous stretch in the air with no fixed floor anywhere below the fighter
weapon visit   an unarmed stretch within 100 units of a resting or falling weapon, as in the
               earlier input study (experiments/inputs-32-20261125/report.py)
"""
from __future__ import annotations

import argparse
import csv

import numpy as np
import torch

from common import ATTACK, CHECKPOINTS, DODGE, FIGURES, JUMP, RUNS, Game, load_index

NEAR, REACH = 300, 100
WEAPONS = (1, 102, 103, 106, 107, 115, 116, 118, 120, 123, 127, 130, 133, 143, 146, 165)
COUNTS = ("alive_ticks", "air_ticks", "jumps", "dodges", "attacks", "attacks_near", "attacks_landed",
          "hits_air", "hits_ground", "excursions", "excursions_lost", "weapon_visits", "weapon_pickups")


def rising(flag):
    out = np.zeros(len(flag), bool)
    out[1:] = flag[1:] & ~flag[:-1]
    return out


def changed(value):
    out = np.zeros(len(value), bool)
    out[1:] = value[1:] != value[:-1]
    return out


def moves(game, who=0):
    """First and last tick of each attack that fighter `who` starts."""
    moving = game.in_move[:, who] != 0
    pressed = game.mask[:, who] & ATTACK != 0
    for start in np.flatnonzero(rising(moving) & game.alive.all(1)):
        if not pressed[max(0, start - 6):start + 1].any():  # a weapon throw also enters a move
            continue
        end = start
        while end + 1 < game.ticks and moving[end + 1]:
            end += 1
        yield start, end


def attacks(game):
    """Start tick, opponent offset in the facing direction, opponent height offset, landed."""
    landed = changed(game.hit_taken_at[:, 1])
    rows = []
    for start, end in moves(game):
        forward = -1 if game.facing_left[start, 0] else 1
        rows.append((start, forward * (game.x[start, 1] - game.x[start, 0]), game.y[start, 1] - game.y[start, 0],
                     bool(landed[start:end + 2].any())))
    return rows


def fixed_floors(game, geometry):
    """Height, left end and right end of each floor that stays put. Heights grow downward."""
    return [(c["y1"], min(c["x1"], c["x2"]), max(c["x1"], c["x2"])) for c in geometry["collisions"]
            if c["y1"] == c["y2"] and c["x1"] != c["x2"] and c["type"] in ("HardCollision", "SoftCollision")
            and game.fixed(c.get("plat_id", -1))]


def over_floor(game, geometry, who=0):
    """True where a fixed floor lies somewhere below fighter `who`, by default the policy's."""
    x, y = game.x[:, who], game.y[:, who]
    out = np.zeros(game.ticks, bool)
    for height, left, right in fixed_floors(game, geometry):
        out |= (x >= left) & (x <= right) & (y <= height + 5)
    return out


def weapon_visits(game):
    """Visits and confirmed pickups, matching the picked item to one that was within reach."""
    alive, held = game.alive[:, 0], game.held_kind[:, 0]
    ids, state = game.item("item_id"), game.item("state")
    weapon = (game.item("present") > 0) & np.isin(ids, WEAPONS)
    close = (weapon & np.isin(state, (0, 2))
             & ((game.item("x") - game.x[:, :1]) ** 2 + (game.item("y") - game.y[:, :1]) ** 2 <= REACH ** 2))
    eligible = alive & (held == 0) & close.any(1)
    ends = np.flatnonzero(eligible[:-1] & ~eligible[1:])
    acquired = (held[:-1] == 0) & (held[1:] == 1) & alive[:-1] & alive[1:]
    other = (game.held_kind[:-1, 1] == 0) & (game.held_kind[1:, 1] == 1)
    identity = np.stack([ids, game.item("uid"), game.item("created")], -1)
    pickups = 0
    for t in ends[acquired[ends]]:
        picked = weapon[t + 1] & (state[t + 1] == 7)
        matching = {tuple(row) for row in identity[t, close[t]]} & {tuple(row) for row in identity[t + 1, picked]}
        pickups += len(matching) == 1 and not other[t]
    return len(ends), pickups


def measure(game, geometry):
    alive, air = game.in_play[:, 0], game.airborne[:, 0] != 0
    hit = changed(game.hit_taken_at[:, 0]) & alive
    before = np.roll(air, 1)
    started = attacks(game)
    off = alive & air & ~over_floor(game, geometry)  # standing on a moving platform is not off the stage
    exits = np.flatnonzero(off[:-1] & ~off[1:])  # an excursion still open at the last tick is not counted
    visits, pickups = weapon_visits(game)
    lives = np.flatnonzero(alive[:-1] & ~alive[1:])
    assert len(lives) == game.entry["stocks_lost"], game.entry["header"]  # every life lost, and nothing else
    return dict(alive_ticks=alive.sum(), air_ticks=(alive & air).sum(),
                jumps=(rising(game.mask[:, 0] >> JUMP & 1 == 1) & alive).sum(),
                dodges=(rising(game.mask[:, 0] >> DODGE & 1 == 1) & alive).sum(),
                attacks=len(started), attacks_near=sum(np.hypot(dx, dy) <= NEAR for _, dx, dy, _ in started),
                attacks_landed=sum(landed for *_, landed in started),
                hits_air=(hit & before).sum(), hits_ground=(hit & ~before).sum(),
                excursions=len(exits), excursions_lost=(~alive[exits + 1]).sum(),
                weapon_visits=visits, weapon_pickups=pickups), started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("populations", nargs="+", choices=("development", "bank"))
    args = parser.parse_args()
    stages = torch.load(RUNS / CHECKPOINTS[0][0], map_location="cpu", weights_only=True)["assets"]["stages"]
    FIGURES.mkdir(parents=True, exist_ok=True)
    for population in args.populations:
        rows, scatter = [], []
        for entry in load_index(population):
            game = Game(entry)
            counts, started = measure(game, stages[game.stage])
            rows.append(dict(games=entry["games"], setup_id=entry["setup_id"], policy_slot=entry["policy_slot"],
                             level=entry["level"], **{name: int(counts[name]) for name in COUNTS}))
            # Every attack against the Chosen bot by the first and last checkpoint, for the scatter.
            if population == "bank" and entry["level"] == 8 and entry["games"] in (0, 4096):
                scatter += [dict(games=entry["games"], setup_id=entry["setup_id"], policy_slot=entry["policy_slot"],
                                 forward=round(float(dx)), up=round(float(-dy)), landed=int(landed))
                            for _, dx, dy, landed in started]
        for name, table in ((f"fights-{population}.csv", rows), ("attacks-chosen.csv", scatter)):
            table.sort(key=lambda row: (row["games"], row["setup_id"], row["policy_slot"]))  # attacks stay in time order
            if table:
                with (FIGURES / name).open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
                    writer.writeheader()
                    writer.writerows(table)
        print(population, len(rows), "games", len(scatter), "attacks listed")


if __name__ == "__main__":
    main()
