"""Check that recomputed button probabilities are the ones each checkpoint produced in play.

For two games per checkpoint and population (one per fighter slot) the audit compares
  inputs        the model inputs rebuilt from the recording with the inputs captured live
  probabilities the recomputed distribution with the probabilities logged while playing
and, for one of them, the history the output depends on. For every indexed game it checks
  alignment     the mask sampled at one tick is the recorded input of the next tick.
With `baseline` it also checks, once the caches exist, that the edit test's unedited 32-tick
windows give the same probabilities as the full recorded games at the same ticks.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch

from brawl_lab import state_v6
from common import (CACHE, CHECKPOINTS, DODGE, FIGURES, JUMP, RUNS, Game, load_index, load_policy,
                    log_probabilities, observation)

TICK_MS = 16


def alignment(entry):
    """Sampled masks that equal the game's recorded input on the following tick."""
    game = Game(entry)
    with np.load(RUNS / entry["sidecar"], allow_pickle=False) as side:
        rows, masks = side["t"] // TICK_MS, side["mask"] & 1023
    keep = rows + 1 < game.ticks
    return int((game.mask[rows[keep] + 1, 0] == masks[keep]).sum()), int(keep.sum())


def replay(entry, policy, checkpoint):
    obs = observation(entry, checkpoint)
    logp = log_probabilities(policy, obs)
    out = {}
    with np.load(RUNS / entry["sidecar"], allow_pickle=False) as side:
        ticks = side["input_t"] // TICK_MS
        same = [np.array_equal(side[f"input_{name}"][:, 0], obs[name][ticks]) for name in state_v6.PER_TICK]
        same.append(bool((side["input_static"] == obs["static"]).all()))
        out.update(input_ticks=len(ticks), input_arrays=len(same), input_arrays_identical=int(sum(same)))
        rows = torch.from_numpy(side["t"] // TICK_MS)
        top = logp[rows[:, None], torch.from_numpy(side["top_masks"])].exp().numpy()
        out.update(decisions=len(rows), top5_probability_max_error=float(np.abs(top - side["top_probs"]).max()),
                   top1_agreement=float((logp[rows].argmax(1).numpy() == side["top_masks"][:, 0]).mean()))
        if "action_logp" in side:
            sampled = logp[rows, torch.from_numpy(side["mask"] & 1023)].numpy()
            out["sampled_logp_max_error"] = float(np.abs(sampled - side["action_logp"]).max())
    return out, obs, logp


@torch.no_grad()
def history(policy, obs, logp, samples=64):
    """The output must depend on exactly the last 32 ticks."""
    ticks = np.linspace(600, len(obs["ff"]) - 600, samples).astype(int)

    def last(start, end, swap=None):
        window = {name: value[start:end].copy() for name, value in obs.items() if name != "static"}
        if swap is not None:  # overwrite one tick with the state from eight seconds later
            for name in window:
                window[name][swap - start] = obs[name][swap + 500]
        window["static"] = obs["static"]
        hidden = policy.hidden(state_v6.batch_tensors([window]))[0, -1]
        return torch.log_softmax(policy.head(hidden).unflatten(-1, (policy.chunk, -1))[0].double(), -1)

    def gap(a, b):  # largest change in the probability of any mask
        return float((a.exp() - b.exp()).abs().max())

    exact = [gap(last(t - 31, t + 1), logp[t]) for t in ticks]
    outside = [gap(last(t - 32, t + 1, swap=t - 32), logp[t]) for t in ticks]
    inside = [gap(last(t - 32, t + 1, swap=t - 31), logp[t]) for t in ticks]
    return dict(samples=samples, last_32_ticks_only_max_change=max(exact),
                tick_33_back_replaced_max_change=max(outside), tick_32_back_replaced_mean_change=float(np.mean(inside)))


def baseline(name, population):
    """Largest gap between an unedited window's probabilities and the full game's at the same tick."""
    z = np.load(CACHE / f"{name}.npz")
    worst, windows = 0.0, 0
    for number, game in enumerate(z["keys"]):
        own = z["game"] == number
        for c, games in enumerate(z["checkpoints"]):
            with np.load(CACHE / "outputs" / population / f"{game}__c{games:04d}.npz") as full:
                whole = np.stack([full["attack"], full["buttons"][:, JUMP], full["buttons"][:, DODGE]], -1)[z["tick"][own]]
            if own.any():
                worst = max(worst, float(np.abs(whole - z["probabilities"][own, 0, c]).max()))
            windows += int(own.sum())
    return dict(windows=windows, max_probability_difference=worst)


def main():
    path = FIGURES / "audit.json"
    if sys.argv[1:] == ["baseline"]:  # needs the caches written by outputs.py and edits.py
        report = json.loads(path.read_bytes())
        report["unedited_windows"] = baseline("edits", "development")
        print(json.dumps(report["unedited_windows"]))
        path.write_text(json.dumps(report, indent=1) + "\n")
        return
    indexes = {name: load_index(name) for name in ("development", "bank")}
    report = {"alignment": {}, "checkpoints": {}}
    for name, index in indexes.items():
        counts = np.array([alignment(entry) for entry in index])
        report["alignment"][name] = dict(games=len(index), decisions=int(counts[:, 1].sum()),
                                         equal_to_next_recorded_input=int(counts[:, 0].sum()))
    for games in CHECKPOINTS:
        policy, checkpoint = load_policy(games)
        entry_report = report["checkpoints"][str(games)] = dict(sha256=CHECKPOINTS[games][2], step=CHECKPOINTS[games][1],
                                                               replayed=[])
        for name, index in indexes.items():
            for slot in (0, 1):
                entry = next((e for e in index if e["games"] == games and e["policy_slot"] == slot), None)
                if entry is None:
                    continue
                result, obs, logp = replay(entry, policy, checkpoint)
                entry_report["replayed"].append(dict(population=name, setup_id=entry["setup_id"], policy_slot=slot, **result))
                if "history" not in entry_report:
                    entry_report["history"] = history(policy, obs, logp)
        print(games, json.dumps(entry_report["replayed"][0]), json.dumps(entry_report["history"]), flush=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    if path.exists() and "unedited_windows" in (previous := json.loads(path.read_bytes())):
        report["unedited_windows"] = previous["unedited_windows"]
    path.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
