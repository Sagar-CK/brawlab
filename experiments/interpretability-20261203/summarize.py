"""Reduce the private per-tick caches to the small tables published with the figures.

edits.csv        per game, edited distance and checkpoint: moments, summed press probabilities and
                 the number of moments where a press has probability above one half
edit-groups.csv  the same sums per setup for imitation, PPO 2,048 and PPO 4,096, with the moments
                 grouped by the recorded distance and by the direction the policy's fighter held
edits-bank.csv, edit-groups-bank.csv
                 the same test on bank games, including games PPO 4,096 played itself
recorded.csv     the unedited recordings of the same development games, per source and setup:
                 ticks where a press would be new and the summed press probabilities, by recorded
                 distance and by whether the policy's fighter is grounded, plus the number of
                 ticks that meet the edit test's rule, before moments are spaced apart
dodge-response.csv
                 the same recordings around each threat (skills.py), per setup, starting distance
                 and tick counted from the threat's first tick: moments where the fighter is free
                 with Dodge up, and each checkpoint's summed probability of pressing Dodge
dodge-windows.csv, dodge-windows-bank.csv
                 those sums over the 8 ticks before a threat and its first 12 ticks, per source
                 and setup, on the development games and on the bank games of the edit test
"""
from __future__ import annotations

import argparse
import csv

import numpy as np
import torch

import edits
import skills
from common import ATTACK, CACHE, CHECKPOINTS, DODGE, FIGURES, GAMES, JUMP, RUNS, Game, key, load_index

RECORDED = (0, 300, 600)  # recorded distance between the fighters is grouped from each value up, in world units
LIKELY = .5
GROUPED = (0, 2048, 4096)  # checkpoints kept in the grouped tables
LEFT, RIGHT = 2, 3  # button bits
AROUND = range(-8, 29)  # ticks counted from the first tick of a threat
WINDOWS = {"before": range(-8, 0), "first_12": range(0, 12)}


def write(name, rows):
    with (FIGURES / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def held(game, ticks):
    """Sideways direction the policy's fighter holds at each tick, relative to the opponent."""
    side = game.x[ticks, 1] >= game.x[ticks, 0]  # opponent to the right
    left, right = (game.mask[ticks, 0] >> LEFT & 1 == 1), (game.mask[ticks, 0] >> RIGHT & 1 == 1)
    return np.where(left == right, "none", np.where(right == side, "toward", "away"))


def edited(population, name, groups):
    z = np.load(CACHE / f"{name}.npz")
    assert list(z["checkpoints"]) == list(GAMES) and tuple(z["targets"]) == edits.TARGETS
    games = {key(e): e for e in load_index(population)}
    probabilities = z["probabilities"].astype(np.float64)
    distances = ("recorded", *map(str, z["targets"]))
    rows, grouped = [], {}
    for number, entry in enumerate(games[str(k)] for k in z["keys"]):
        mine = z["game"] == number
        if not mine.any():
            continue
        own = probabilities[mine]
        for d, distance in enumerate(distances):
            for c, checkpoint in enumerate(GAMES):
                attack, jump = own[:, d, c, :2].sum(0)
                likely = (own[:, d, c, :2] > LIKELY).sum(0)  # moments where the press is the probable next input
                rows.append(dict(played_by=entry["games"], setup_id=entry["setup_id"], policy_slot=entry["policy_slot"],
                                 distance=distance, checkpoint=checkpoint, moments=len(own),
                                 attack=f"{attack:.4f}", jump=f"{jump:.4f}",
                                 attack_likely=int(likely[0]), jump_likely=int(likely[1])))
        recorded_from = np.array(RECORDED)[np.searchsorted(RECORDED, z["recorded_distance"][mine], "right") - 1]
        for grouping, labels in (("recorded_from", recorded_from.astype(str)), ("held", held(Game(entry), z["tick"][mine]))):
            for label in np.unique(labels):
                cell = grouped.setdefault((entry["setup_id"], grouping, str(label)), np.zeros((len(distances), len(GAMES), 3)))
                cell[..., 0] += (labels == label).sum()
                cell[..., 1:] += own[labels == label][..., :2].sum(0)
    rows.sort(key=lambda row: (row["played_by"], row["setup_id"], row["policy_slot"]))
    write(f"{name}.csv", rows)
    write(groups, [dict(setup_id=setup, grouping=grouping, group=label, distance=distance, checkpoint=checkpoint,
                        moments=int(cell[d, c, 0]), attack=f"{cell[d, c, 1]:.4f}", jump=f"{cell[d, c, 2]:.4f}")
                   for (setup, grouping, label), cell in sorted(grouped.items())
                   for d, distance in enumerate(distances) for c, checkpoint in enumerate(GAMES) if checkpoint in GROUPED])
    print(f"{name}: {len(probabilities)} edited moments from {len(set(z['game']))} of {len(z['keys'])} games")


def recorded(index, stages):
    cells = {}
    for entry in index:
        game = Game(entry)
        mask, both = game.mask[:, 0], game.alive.all(1)
        free = both & (game.in_move[:, 0] == 0) & (game.dodging[:, 0] == 0) & (game.stun_state[:, 0] == 0)
        distance = np.hypot(game.x[:, 0] - game.x[:, 1], game.y[:, 0] - game.y[:, 1])
        band = np.searchsorted(RECORDED, np.where(both, distance, 0), "right") - 1
        grounded = game.airborne[:, 0] == 0
        new = {"attack": free & (mask & ATTACK == 0), "jump": free & (mask >> JUMP & 1 == 0)}  # the press is not held yet
        rule = np.zeros(game.ticks, bool)  # every tick the edit test could have used
        rule[[t for t, _ in edits.qualifying(game, edits.floors(stages[game.stage]))]] = True
        for c, checkpoint in enumerate(GAMES):
            with np.load(CACHE / "outputs/development" / f"{key(entry)}__c{checkpoint:04d}.npz") as z:
                p = {"attack": z["attack"].astype(np.float64), "jump": z["buttons"][:, JUMP].astype(np.float64)}
            for b in range(len(RECORDED)):
                for state, on_ground in (("grounded", True), ("airborne", False)):
                    here = (band == b) & (grounded == on_ground)
                    cell = cells.setdefault((entry["games"], entry["setup_id"], RECORDED[b], state, checkpoint), np.zeros(5))
                    cell += [(new["attack"] & here).sum(), p["attack"][new["attack"] & here].sum(),
                             (new["jump"] & here).sum(), p["jump"][new["jump"] & here].sum(), (rule & here).sum()]
    write("recorded.csv", [dict(played_by=source, setup_id=setup, recorded_from=band, fighter=state, checkpoint=checkpoint,
                                attack_ticks=int(cell[0]), attack=f"{cell[1]:.4f}", jump_ticks=int(cell[2]),
                                jump=f"{cell[3]:.4f}", edit_rule_ticks=int(cell[4]))
                           for (source, setup, band, state, checkpoint), cell in sorted(cells.items())])
    rule_ticks = sum(cell[4] for (*_, checkpoint), cell in cells.items() if checkpoint == GAMES[0])
    print(f"recorded: {len(index)} games, the edit's rule holds on {int(rule_ticks)} ticks")


def responses(population, index, name, curve=None):
    """Each checkpoint's Dodge probability around the threats in the same recorded games."""
    curves, windows = {}, {}
    for entry in index:
        game = Game(entry)
        up = skills.free(game) & (game.mask[:, 0] >> DODGE & 1 == 0)  # a Dodge press would be new
        idle = game.in_move[:, 1] == 0
        p = []
        for checkpoint in GAMES:
            with np.load(CACHE / "outputs" / population / f"{key(entry)}__c{checkpoint:04d}.npz") as z:
                p.append(z["buttons"][:, DODGE].astype(np.float64))
        p = np.stack(p)
        for threat in skills.threats(game, skills.attacks(game, 1), skills.attacks(game, 0)):
            band = 0 if threat["distance"] < 300 else 300  # threats start within 600 units
            for offset in AROUND:
                tick = threat["attack"]["start"] + offset
                # Before the threat, the opponent must not be in an earlier attack.
                if 0 <= tick < game.ticks and up[tick] and (offset >= 0 or idle[tick]):
                    row = np.concatenate([[1], p[:, tick]])
                    curves[entry["setup_id"], band, offset] = curves.get((entry["setup_id"], band, offset), 0) + row
                    for window, members in WINDOWS.items():
                        if offset in members:
                            cell = (entry["games"], entry["setup_id"], band, window)
                            windows[cell] = windows.get(cell, 0) + row

    def columns(cell):
        return dict(moments=int(cell[0]), **{str(c): f"{v:.4f}" for c, v in zip(GAMES, cell[1:])})

    if curve:
        write(curve, [dict(setup_id=setup, starts_from=band, tick=offset, **columns(cell))
                      for (setup, band, offset), cell in sorted(curves.items())])
    write(name, [dict(played_by=source, setup_id=setup, starts_from=band, window=window, **columns(cell))
                 for (source, setup, band, window), cell in sorted(windows.items())])
    print(f"{name}: {len(index)} games, {sum(int(c[0]) for (*_, w), c in windows.items() if w == 'first_12')} moments "
          "in the first 12 ticks of a threat")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", nargs="*", default=["edits", "edits-bank", "recorded", "dodges", "dodges-bank"])
    args = parser.parse_args()
    if "edits" in args.tables:
        edited("development", "edits", "edit-groups.csv")
    if "edits-bank" in args.tables:
        edited("bank", "edits-bank", "edit-groups-bank.csv")
    if "recorded" in args.tables:
        index = [e for e in load_index("development") if e["games"] in (0, 2048)]
        stages = torch.load(RUNS / CHECKPOINTS[0][0], map_location="cpu", weights_only=True)["assets"]["stages"]
        recorded(index, stages)
    if "dodges" in args.tables:
        index = [e for e in load_index("development") if e["games"] in (0, 2048)]
        responses("development", index, "dodge-windows.csv", "dodge-response.csv")
    if "dodges-bank" in args.tables:
        kept = set(np.load(CACHE / "edits-bank.npz")["keys"].tolist())  # the bank games of the edit test
        responses("bank", [e for e in load_index("bank") if key(e) in kept], "dodge-windows-bank.csv")


if __name__ == "__main__":
    main()
