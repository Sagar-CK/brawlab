"""Outcome labels on the policy's own arena matches: training data that favours attacks that land and discourages
attacks that get punished (reward-weighted self-imitation; brawl_lab.train_v5 --outcome-weight).

The policy matches its teacher on how often it attacks but not on when: within 500 ms of an attack press, the teacher
lands a hit first 37% of the time and is hit first 16%; round 6's best model 27% and 23%. For every attack press of
the policy fighter (Light or Heavy goes down), what follows within 500 ms:
  good     the opponent takes damage before the policy fighter does
  bad      the policy fighter takes damage first, and deals none before it
  neutral  neither (a whiff nobody punished): not used
Each match is converted like a collector match (brawl_lab.collector_dataset, slim), plus
  expert   [T, 2] int16: the policy fighter's own held masks, except at bad presses, where the label is the mask held
           the tick before (not pressing); -1 for the opponent
  outcome  [T, 2] int8: 1 good, 2 bad at the policy fighter's press rows, else 0
train_v5 scores only the rows with an outcome in these matches: the policy's other ticks teach nothing. Listed in
<out>/manifest.json as brawl_lab.state_dagger's (mode "outcome", agreement 1), split by the schedule seed.

Usage: python -m brawl_lab.state_outcome runs/arena/native-* --out data/state/dagger/outcome-1k [--val-percent 10]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .collector_dataset import convert as convert_match
from .state_arena import complete
from .state_dagger import INPUT_MASK, split_of

DAMAGE = 4  # index of damage in collector_dataset.FIELDS
ATTACKS = (1 << 6) | (1 << 7)  # Heavy, Light
WINDOW = 500 // 16  # ticks


def outcomes(held, damage, j):
    """Press rows of fighter j and their outcome codes (1 good, 2 bad, 0 neutral)."""
    rows = np.nonzero((held[1:, j] & ~held[:-1, j] & ATTACKS) != 0)[0] + 1  # an attack button goes down
    hit = np.diff(damage, axis=0, prepend=damage[:1]) > 0  # [T, 2]: damage went up (it drops to 0 on a KO)
    mine, theirs = np.nonzero(hit[:, j])[0], np.nonzero(hit[:, 1 - j])[0]
    codes = np.zeros(len(rows), np.int8)
    for k, p in enumerate(rows):
        dealt = theirs[(theirs > p) & (theirs <= p + WINDOW)]
        taken = mine[(mine > p) & (mine <= p + WINDOW)]
        if len(dealt) and (not len(taken) or dealt[0] <= taken[0]):
            codes[k] = 1
        elif len(taken):
            codes[k] = 2
    return rows, codes


def add_outcomes(header_path, npz_path):
    """Write expert and outcome arrays into a converted match; returns (good, bad, neutral) press counts."""
    h = json.loads(header_path.read_text())
    if h.get("policy") is None:
        raise ValueError("not a policy match")
    j = h["policy"].get("entity_index", 0)
    z = dict(np.load(npz_path, allow_pickle=False))
    held = np.nan_to_num(z["state"][..., INPUT_MASK]).astype(np.int64) & 1023
    damage = np.nan_to_num(z["state"][..., DAMAGE].astype(np.float64))
    rows, codes = outcomes(held, damage, j)
    expert = np.full(held.shape, -1, np.int16)
    expert[:, j] = held[:, j]
    bad = rows[codes == 2]
    expert[bad, j] = held[bad - 1, j]
    outcome = np.zeros(held.shape, np.int8)
    outcome[rows, j] = codes
    z["expert"], z["outcome"], z["expert_mode"] = expert, outcome, np.array("outcome")
    np.savez_compressed(npz_path, **z)
    return int((codes == 1).sum()), int((codes == 2).sum()), int((codes == 0).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", type=Path, nargs="+", help="brawl_lab.state_arena --out folders (policy matches)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--val-percent", type=int, default=10)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    old = {m["file"]: m for m in json.loads(manifest_path.read_text())["matches"]} if manifest_path.exists() else {}
    entries, skipped = dict(old), {}
    for run in args.runs:
        for header in sorted((run / "matches").glob("*.json")):
            name = header.name[:-5] + ".npz"
            if name in entries:  # file names carry the copy and a timestamp, so they don't repeat across runs
                continue
            h = json.loads(header.read_text())
            if not complete(h):
                skipped["incomplete"] = skipped.get("incomplete", 0) + 1
                continue
            path, status = convert_match(header, args.out, slim=True)
            if path is None:
                skipped[status] = skipped.get(status, 0) + 1
                continue
            try:
                good, bad, neutral = add_outcomes(header, Path(path))
            except ValueError as error:
                Path(path).unlink()
                skipped[str(error)] = skipped.get(str(error), 0) + 1
                continue
            report = json.loads(str(np.load(path)["report"]))
            seed = h["config"].get("forced_seed")
            entries[name] = {"file": name, "ticks": report["ticks"], "minutes": round(report["ticks"] * 16 / 60000, 2),
                             "split": split_of(seed, args.val_percent), "entities": report["entities"],
                             "difficulty": report["difficulty"], "stage": report["stage"], "seed": seed,
                             "opponent_level": h["config"]["difficulty"][1], "mode": "outcome", "agreement": 1.0,
                             "good": good, "bad": bad, "neutral": neutral, "run": str(run)}
    matches = sorted(entries.values(), key=lambda m: m["file"])
    hours = {s: round(sum(m["ticks"] for m in matches if m["split"] == s) * 16 / 3.6e6, 2) for s in ("train", "val")}
    presses = {k: sum(m[k] for m in matches) for k in ("good", "bad", "neutral")}
    summary = {"matches": len(matches), "hours": hours, "skipped": skipped, "presses": presses,
               "by_mode": {"outcome": {"matches": len(matches), "agreement": 1.0}}}
    manifest_path.write_text(json.dumps({"summary": summary, "matches": matches}, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
