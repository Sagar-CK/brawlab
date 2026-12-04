"""Slide the recorded opponent along the floor in the model's input and recompute the next buttons.

An edited input is not a played game. This measures how each checkpoint's output depends on
where its input places the opponent, with the rest of the 32-tick history left as recorded.

A moment qualifies when both fighters stand on the same static floor, the policy's fighter is
free to act and holds none of Light, Heavy, Jump or Dodge. The opponent's whole 32-tick path,
with its active hitboxes, is shifted sideways so that it ends at each target distance on the
side where it was recorded. Moments are kept only if every shifted grounded position still
lies on a floor, so each checkpoint reads the same moments at every distance.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from brawl_lab import state_v6
from common import (ATTACK, CACHE, DODGE, GAMES, JUMP, Game, key, load_index, load_policy, observation)

TARGETS = (100, 200, 300, 400, 600, 800)  # horizontal distance to the opponent, in world units
SPACING = 125  # ticks between sampled moments in one game (2 seconds)
HISTORY = 32
PRESSES = (1 << JUMP) | (1 << DODGE) | ATTACK
BITS = torch.tensor([[mask >> bit & 1 for bit in range(10)] for mask in range(1024)], dtype=torch.float64)
HAS_ATTACK = torch.tensor([mask & ATTACK != 0 for mask in range(1024)], dtype=torch.float64)


def floors(geometry):
    """Static horizontal surfaces as (height, left, right)."""
    return [(c["y1"], min(c["x1"], c["x2"]), max(c["x1"], c["x2"])) for c in geometry["collisions"]
            if c["y1"] == c["y2"] and c["x1"] != c["x2"] and c.get("plat_id", -1) < 0
            and c["type"] in ("HardCollision", "SoftCollision")]


def supported(x, y, surfaces, tolerance=5):
    """A grounded fighter is recorded one unit above the surface it stands on."""
    out = np.zeros(np.shape(x), bool)
    for height, left, right in surfaces:
        out |= (np.abs(y + 1 - height) <= tolerance) & (x >= left) & (x <= right)
    return out


def qualifying(game, surfaces):
    """Every tick that meets the rule, with the sideways shift that reaches each target distance."""
    own, opp = 0, 1
    grounded = game.alive & (game.airborne == 0) & supported(game.x, game.y, surfaces)
    free = (game.in_move[:, own] == 0) & (game.dodging[:, own] == 0) & (game.stun_state[:, own] == 0)
    eligible = (grounded.all(1) & free & (game.mask[:, own] & PRESSES == 0)
                & (np.abs(game.y[:, own] - game.y[:, opp]) <= 5))
    for t in np.flatnonzero(eligible):
        if t < HISTORY - 1:
            continue
        window = slice(t - HISTORY + 1, t + 1)
        side = 1.0 if game.x[t, opp] >= game.x[t, own] else -1.0
        shift = [game.x[t, own] + side * target - game.x[t, opp] for target in TARGETS]
        standing = game.alive[window, opp] & (game.airborne[window, opp] == 0)
        if all(supported(game.x[window, opp][standing] + s, game.y[window, opp][standing], surfaces).all()
               for s in shift):
            yield t, shift


def moments(game, surfaces):
    """Ticks to edit, at least SPACING apart, and their shifts."""
    picked, shifts, last = [], [], -SPACING
    for t, shift in qualifying(game, surfaces):
        if t - last >= SPACING:
            picked.append(t)
            shifts.append(shift)
            last = t
    return np.array(picked, int), np.array(shifts, np.float32).reshape(len(picked), len(TARGETS))


def edited(obs, t, shift):
    """The 32 ticks ending at t, with the opponent and its hitboxes moved `shift` units sideways."""
    window = {name: value[t - HISTORY + 1:t + 1].copy() for name, value in obs.items() if name != "static"}
    window["static"] = obs["static"]
    if shift:
        there = window["ff"][:, 1, 0] > 0
        window["ff"][there, 1, 1] = (window["ff"][there, 1, 1].astype(np.float32) + shift / 1000).astype(np.float16)
        active = window["pwc"][:, 1, :, 0] > 0
        for column in (0, 2):  # hitbox x and its origin x
            values = window["pwf"][:, 1, :, column]
            values[active] = (values[active].astype(np.float32) + shift / 1000).astype(np.float16)
    return window


@torch.no_grad()
def press_probabilities(policy, windows, batch=96):
    """P(next mask contains Light or Heavy), P(contains Jump), P(contains Dodge) for each window."""
    out = []
    for start in range(0, len(windows), batch):
        hidden = policy.hidden(state_v6.batch_tensors(windows[start:start + batch]))[:, -1]
        p = torch.softmax(policy.head(hidden).unflatten(-1, (policy.chunk, -1))[:, 0].double(), -1)
        marginal = p @ BITS
        out.append(torch.stack([p @ HAS_ATTACK, marginal[:, JUMP], marginal[:, DODGE]], -1))
    return torch.cat(out).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", default="development")
    parser.add_argument("--played-by", default="0,2048")
    parser.add_argument("--checkpoints", default=",".join(map(str, GAMES)))
    parser.add_argument("--fixtures-every", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--name", default="edits")
    args = parser.parse_args()
    played_by = {int(n) for n in args.played_by.split(",")}
    checkpoints = [int(n) for n in args.checkpoints.split(",")]
    fixtures = sorted({(e["setup_id"], e["policy_slot"]) for e in load_index(args.index)})[::args.fixtures_every]
    index = [e for e in load_index(args.index) if e["games"] in played_by
             and (e["setup_id"], e["policy_slot"]) in fixtures]
    rows, probabilities = [], []
    for games in checkpoints:
        policy, checkpoint = load_policy(games, args.threads)
        started, result = time.time(), []
        for number, entry in enumerate(index):
            game = Game(entry)
            ticks, shifts = moments(game, floors(checkpoint["assets"]["stages"][game.stage]))
            if not len(ticks):
                continue
            obs = observation(entry, checkpoint)
            windows = [edited(obs, t, s) for t, row in zip(ticks, shifts) for s in (0.0, *row)]
            result.append(press_probabilities(policy, windows).reshape(len(ticks), len(TARGETS) + 1, 3))
            if games == checkpoints[0]:
                rows += [(number, t, abs(game.x[t, 0] - game.x[t, 1])) for t in ticks]
        probabilities.append(np.concatenate(result))
        print(f"checkpoint {games}: {len(probabilities[-1])} moments in {time.time() - started:.0f} s", flush=True)
    rows = np.array(rows)
    np.savez_compressed(CACHE / f"{args.name}.npz",
                        probabilities=np.stack(probabilities, 2),  # [moment, unedited + targets, checkpoint, button]
                        game=rows[:, 0].astype(int), tick=rows[:, 1].astype(int), recorded_distance=rows[:, 2],
                        keys=np.array([key(e) for e in index]), levels=np.array([e["level"] for e in index]),
                        played_by=np.array([e["games"] for e in index]),
                        checkpoints=np.array(checkpoints), targets=np.array(TARGETS))


if __name__ == "__main__":
    main()
