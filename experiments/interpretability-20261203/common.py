"""Shared paths, checkpoints and loaders for the checkpoint interpretability study.

Weights and recordings are private and stay under runs/, which Git ignores. Set
BRAWL_LAB_RUNS to read an archive kept in another checkout. Per-tick caches go to
BRAWL_LAB_CACHE, by default runs/interpretability-20261203 in this checkout.

Run the steps in this order. Only the last two read nothing private.
  index.py      list and check the archived games
  audit.py      inputs, logged probabilities, history length and action alignment
  behavior.py   per-game counts in the games each checkpoint played
  skills.py     per-game counts of strings, launches, dodges and returns to the stage
  outputs.py    every checkpoint's button probabilities on the same recorded games
  edits.py      the same, with the recorded opponent moved in the input
  summarize.py  reduce the caches to the published tables
  anchor.py     pick and locate the filmed moment drawn in the figure
  strips.py     cut the film frames of one string and one answered dodge
  docs/figures/interpretability-20261203/review.py   estimates and intervals
  docs/figures/interpretability-20261203/plot.py     figures
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from brawl_lab import state_v5 as v5, state_v6  # noqa: E402
from brawl_lab.state_fields import COLUMNS, EXTRA_COLUMNS, V3_COLUMNS  # noqa: E402

RUNS = Path(os.environ.get("BRAWL_LAB_RUNS", REPO / "runs"))
CACHE = Path(os.environ.get("BRAWL_LAB_CACHE", REPO / "runs/interpretability-20261203"))
FIGURES = REPO / "docs/figures/interpretability-20261203"

# Cumulative PPO training games -> weights under runs/, optimizer step, SHA-256 of the file.
CHECKPOINTS = {
    0: ("ppo-smoke-20261128/parent.pt", 54573,
        "b23cb18ea5281dbc80f32ed99eca93cdd31e29408645d51f7d99ecafdc15d9c9"),
    32: ("ppo-bots-20261128/round-04/policy.pt", 54771,
         "ab6139976bcc423dd94b6f31cb1395dbfe26fa6004cd88c92e54eda3ab084333"),
    128: ("ppo-bots-20261128/round-16/policy.pt", 55326,
          "8aa986f7c0e5be7930adb1a9eec226e321ddee7a5f0f7b791d794fb57e3637bd"),
    256: ("ppo-bots-20261128/round-32/policy.pt", 56214,
          "d82e58da7dc100cd0e203ab2f0dfcead7b996eb814d82ac2cf0bfcb6803c1b53"),
    512: ("ppo-bots-20261128/round-64/policy.pt", 57903,
          "04383800dd09779c924f1237e502593e629d9509e88697817e04cde75f3bbc22"),
    1024: ("ppo-bots-20261128/round-128/policy.pt", 61394,
           "c27e171c3988ea226bbd19942faa93cedbe06def71a2b11c18d0fa516c84f0d1"),
    2048: ("ppo-bots-20261128/round-256/policy.pt", 67582,
           "13d22cee912d67738c8db6965b537c98dc9f3cba3e430b3aa829bf5fa284b7e7"),
    4096: ("ppo-bots-20261128/round-512/policy.pt", 78104,
           "28dbda1e9ee330798cc7a8ce34b11014996b0bd9ebee821161b5a5973e4da281"),
}
GAMES = tuple(CHECKPOINTS)
BUTTONS = ("Up", "Down", "Left", "Right", "Jump", "Neutral", "Heavy", "Light", "Dodge", "Throw")
JUMP, HEAVY, LIGHT, DODGE = 4, 6, 7, 8
ATTACK = (1 << HEAVY) | (1 << LIGHT)
TICK_SECONDS = .016
FIELD_NAMES = {**COLUMNS, **EXTRA_COLUMNS, **V3_COLUMNS}
# Development games: the phase folder that scored each PPO checkpoint.
DEVELOPMENT_PHASES = {32: "eval", 128: "eval128", 256: "eval256", 512: "eval512", 1024: "eval1024",
                      2048: "eval2048"}
BANK_ARMS = {"imitation": 0, "ppo2048": 2048, "ppo4096": 4096}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_policy(games, threads=4):
    """The frozen policy after `games` PPO training games, with its vocabulary and game tables."""
    torch.set_num_threads(threads)
    path, step, sha = CHECKPOINTS[games]
    if digest(RUNS / path) != sha:
        raise ValueError(f"weights for {games} games do not match the recorded SHA-256")
    checkpoint = torch.load(RUNS / path, map_location="cpu", weights_only=True)
    if checkpoint["step"] != step:
        raise ValueError(f"weights for {games} games are at step {checkpoint['step']}, expected {step}")
    return state_v6.load_checkpoint(checkpoint), checkpoint


def observation(entry, checkpoint):
    """Model inputs for a whole recorded game, seen from the policy's fighter slot."""
    record = state_v6.record_from_npz(RUNS / entry["recording"], checkpoint["vocab"], checkpoint["assets"],
                                      first_four_powers=True)
    return state_v6.chunk_of(record, 0, len(record["ff"]), entry["policy_slot"])


@torch.no_grad()
def log_probabilities(policy, obs, stride=512):
    """Log-probability of each of the 1,024 button masks for the next tick, [T, 1024].

    Each tick sees the same 32-tick history as in live play. Only the first of the four
    predicted ticks is sampled when the policy plays, so only that head is returned.
    """
    ticks, out = len(obs["ff"]), []
    for start in range(0, ticks, stride):
        end, left = min(start + stride, ticks), max(0, start - policy.history + 1)
        batch = {name: value[left:end] for name, value in obs.items() if name != "static"}
        batch["static"] = obs["static"]
        hidden = policy.hidden(state_v6.batch_tensors([batch]))[0, start - left:]
        logits = policy.head(hidden).unflatten(-1, (policy.chunk, -1))[:, 0]
        out.append(torch.log_softmax(logits.double(), -1))
    return torch.cat(out)


class Game:
    """One recorded game as named arrays [T, 2], ordered policy fighter then opponent."""

    def __init__(self, entry):
        self.entry = entry
        with np.load(RUNS / entry["recording"], allow_pickle=False) as z:
            self.report = json.loads(str(z["report"]))
            order = [entry["policy_slot"], 1 - entry["policy_slot"]]
            state = z["state"][:, order]
            self.ticks = len(state)
            self.present = np.isfinite(state[..., 0])
            for name in ("x", "y", "vx", "vy", "damage", "life_state", "stocks"):
                setattr(self, name, state[..., v5.FIELDS.index(name)])
            self.mask = np.nan_to_num(state[..., v5.FIELDS.index("input_mask")]).astype(np.int64) & 1023
            raw, columns = z["raw"][:, order], [str(n) for n in z["raw_fields"]]
            for name, column in FIELD_NAMES.items():
                setattr(self, name, np.nan_to_num(raw[..., columns.index(column)]))
            self.items, self.item_fields = z["items"], [str(n) for n in z["item_fields"]]
            assert [str(n) for n in z["platform_fields"]][:4] == ["present", "plat_id", "x", "y"]
            self.platforms = np.nan_to_num(z["platforms"])
        self.alive = self.present & (self.life_state == 0)
        # A grab attack holds its victim in life state 6 for up to 21 ticks without taking the life.
        self.in_play = self.alive | (self.present & (self.life_state == 6))
        self.stage = v5.norm(self.report["stage"])

    def item(self, name):
        return self.items[..., self.item_fields.index(name)]

    def fixed(self, plat_id):
        """True for the stage itself and for a platform that keeps one position through the whole game.

        A platform's stored surfaces are drawn where it sits in the stage file, which is not where
        it is recorded once it moves, so only surfaces that stay put are used as geometry here.
        """
        if plat_id < 0:
            return True
        match = (self.platforms[..., 0] > 0) & (self.platforms[..., 1] == plat_id)
        position = self.platforms[..., 2:4][match]
        return bool(match.any(1).all() and (position == position[0]).all())


def key(entry):
    return f"{entry['games']:04d}_{entry['setup_id']}_{entry['policy_slot']}"


def load_index(name):
    return json.loads((CACHE / f"{name}.json").read_bytes())
