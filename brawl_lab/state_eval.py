"""Score a trained state policy on held-out windows, overall and by the fighter's bot level.

Reads a checkpoint from brawl_lab.state_policy and a split from brawl_lab.state_pack. Every number
is for the last position of each window (full context), next to the repeat-current-input baseline.
Usage: python -m brawl_lab.state_eval runs/RUN/policy-best.pt data/packed/v1/test [--windows 100000]
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import torch

from . import state_inputs
from .state_policy import LEVELS, OWN_DIFFICULTY, OWN_DIFFICULTY_V3, PackedWindows, Policy, calibrate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("--windows", type=int, default=100000)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    run = ckpt["args"]
    data = PackedWindows(args.split, int(run["window"]), vocab=ckpt["vocab"])
    rng = np.random.default_rng(1)
    rows = data.rows(np.sort(rng.choice(data.total, min(args.windows, data.total), replace=False)))
    model = Policy(data.dim, len(ckpt["vocab"]) + 1, int(run["width"]), int(run["layers"]), int(run.get("heads") or 4),
                   window=int(run["window"]), id_sizes=ckpt.get("id_sizes"))
    model.load_state_dict(ckpt["model"])
    model.to(args.device).eval()
    amp = torch.bfloat16 if run.get("amp") == "bf16" and args.device in ("mps", "cuda") else None
    groups = collections.defaultdict(lambda: np.zeros(5))  # windows, correct, repeat correct, changes, change correct
    with torch.no_grad():
        for i in range(0, len(rows), 1024):
            x, ids, y, current = data.batch(rows[i:i + 1024], args.device)
            with torch.autocast(args.device, dtype=amp, enabled=amp is not None):
                logits = model(x, ids)[:, -1].float()
            pred = calibrate(logits, current[:, -1], float(run.get("change_weight", 1.0))).argmax(-1)
            y, current = y[:, -1], current[:, -1]
            level = x[:, -1, OWN_DIFFICULTY if data.inputs == "v2" else state_inputs.level_slice(data.inputs)].argmax(-1)
            changed = y != current
            stats = torch.stack([torch.ones_like(changed), pred == y, current == y, changed, (pred == y) & changed],
                                1).long()
            groups["all"] += stats.sum(0).cpu().numpy()
            for k in level.unique().tolist():
                groups[LEVELS.get(k, str(k))] += stats[level == k].sum(0).cpu().numpy()
    report = {}
    for key, (n, correct, repeat, changes, change_correct) in groups.items():
        report[key] = {"windows": int(n), "accuracy": round(correct / n, 4), "baseline_repeat_accuracy": round(repeat / n, 4),
                       "change_accuracy": round(change_correct / max(changes, 1), 4), "changed_share": round(changes / n, 4)}
    report = {"checkpoint": str(args.checkpoint), "split": str(args.split), "step": ckpt.get("step"), "groups": report}
    text = json.dumps(report, indent=1)
    if args.out:
        args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
