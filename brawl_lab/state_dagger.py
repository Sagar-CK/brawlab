"""DAgger data: arena matches with teacher labels, converted into training matches for brawl_lab.train_v5.

Collect with brawl_lab.state_arena on the expert-label copies (data/game-mod/scripts/make_arena_dagger.py; prefix D
under Rosetta, round 1; prefix E native, round 2 on):
  --expert       the policy plays; its fighter's own bot (the level the policy imitates) decides every step too, and
                 <stem>.expert.bin keeps the mask it would have held. The match is almost always unchanged by it:
                 checked tick by tick against the same match without labels, 5 of 6 matches were identical; in the
                 sixth (Chosen) the opponent's decisions split 70-110 s in (one jump or dodge first), both times it was
                 played and with round 1's and round 2's labels alike. The bot's thinking still reaches some shared game state; not yet found.
                 --expert-clear (default 1, round 2) drops queued attacks the policy didn't follow.
  --reference    the matched control: the bot itself plays the same schedule (identical to --expert-drives, checked
                 tick by tick, and faster since no policy runs); its own held masks are the labels.

Each match is converted like a collector match (brawl_lab.collector_dataset, slim), plus
  expert       [T, 2] int16: the teacher's mask held at each tick, per fighter in entity order; -1 = no label (the
               opponent, and ticks without a step). Row t's label is the mask the teacher chose at step t - 16, the
               same alignment as the held input mask.
  expert_mode  "labels" (the policy drove) or "reference" (the teacher drove)
and listed in <out>/manifest.json (state_manifest layout plus mode and agreement), split by the schedule seed so a
match and its control land in the same split.

Usage: python -m brawl_lab.state_dagger runs/dagger/r1 [more run dirs] --out data/state/dagger/r1 [--val-percent 10]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .collector_dataset import convert as convert_match
from .state_arena import complete, read_expert

INPUT_MASK = 6  # index of input_mask in collector_dataset.FIELDS


def split_of(seed, val_percent):
    h = int(hashlib.sha1(str(seed).encode()).hexdigest(), 16) % 100
    return "val" if h < val_percent else "train"


def add_labels(header_path, npz_path):
    """Write the expert array into a converted match; returns (mode, agreement, logged_match)."""
    h = json.loads(header_path.read_text())
    z = dict(np.load(npz_path, allow_pickle=False))
    t = z["t_ms"].astype(np.int64)
    held = (np.nan_to_num(z["state"][..., INPUT_MASK]).astype(np.int64) & 1023)
    j = (h.get("policy") or {}).get("entity_index", 0)
    expert = np.full((len(t), held.shape[1]), -1, np.int16)
    side = header_path.with_name(header_path.name[:-5] + ".expert.bin")
    if side.exists():
        mode = (h.get("expert") or {}).get("mode", "labels")
        x = read_expert(side)
        rel = x["t"].astype(np.int64) - h["result"]["match_start"]
        row = np.searchsorted(t, rel)
        ok = (row < len(t)) & (t[np.minimum(row, len(t) - 1)] == rel)
        row, x = row[ok], x[ok]
        expert[row, j] = (x["expert"] & 1023).astype(np.int16)
        agreement = float(np.mean((x["expert"] & 1023) == (x["applied"] & 1023)))
        logged = float(np.mean((x["applied"] & 1023) == held[row, j]))
    elif h.get("policy") is None:  # a reference match: the bot drove, its held masks are the labels
        mode, agreement, logged = "reference", 1.0, 1.0
        expert[:, j] = held[:, j].astype(np.int16)
    else:
        raise ValueError("a policy match without labels")
    z["expert"], z["expert_mode"] = expert, np.array(mode)
    np.savez_compressed(npz_path, **z)
    return mode, agreement, logged


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", type=Path, nargs="+", help="brawl_lab.state_arena --out folders")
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
            if name in entries:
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
                mode, agreement, logged = add_labels(header, Path(path))
            except ValueError as error:
                Path(path).unlink()
                skipped[str(error)] = skipped.get(str(error), 0) + 1
                continue
            report = json.loads(str(np.load(path)["report"]))
            seed = h["config"].get("forced_seed")
            entries[name] = {"file": name, "ticks": report["ticks"], "minutes": round(report["ticks"] * 16 / 60000, 2),
                             "split": split_of(seed, args.val_percent), "entities": report["entities"],
                             "difficulty": report["difficulty"], "stage": report["stage"], "seed": seed,
                             "opponent_level": h["config"]["difficulty"][1], "mode": mode,
                             "agreement": round(agreement, 4), "logged_match": round(logged, 4), "run": str(run)}
            if logged < 0.999:
                print(f"warning: {name}: applied masks match the log on only {logged:.2%} of steps", flush=True)
    matches = sorted(entries.values(), key=lambda m: m["file"])
    hours = {s: round(sum(m["ticks"] for m in matches if m["split"] == s) * 16 / 3.6e6, 2) for s in ("train", "val")}
    modes = sorted({m["mode"] for m in matches})
    summary = {"matches": len(matches), "hours": hours, "skipped": skipped,
               "by_mode": {md: {"matches": sum(m["mode"] == md for m in matches),
                                "agreement": round(float(np.mean([m["agreement"] for m in matches if m["mode"] == md])), 4)}
                           for md in modes}}
    manifest_path.write_text(json.dumps({"summary": summary, "matches": matches}, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
