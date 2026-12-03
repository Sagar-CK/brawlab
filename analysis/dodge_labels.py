"""Dodge-press outcomes (a draft of the labels for a dodge loss): for each press of Dodge by fighter j, what follows
within 500 ms: 'bad' if j takes damage; 'good' if the opponent started an attack within 250 ms of the press, within
400 units, and j takes no damage; otherwise neutral. Stats per set, from the training records."""
import json, sys
from pathlib import Path
import numpy as np
import torch
from brawl_lab import state_v5 as v5, train_v5 as t

DODGE, ATTACK = 1 << 8, (1 << 6) | (1 << 7)
W, R = 500 // 16, 250 // 16


def dodge_outcomes(held, damage, x, y, j):
    rows = np.nonzero((held[1:, j] & ~held[:-1, j] & DODGE) != 0)[0] + 1
    hit = np.diff(damage, axis=0, prepend=damage[:1]) > 0
    mine = np.nonzero(hit[:, j])[0]
    opp_att = np.nonzero((held[1:, 1 - j] & ~held[:-1, 1 - j] & ATTACK) != 0)[0] + 1
    near = np.hypot(x[:, 0] - x[:, 1], y[:, 0] - y[:, 1]) * 1000 < 400
    codes = np.zeros(len(rows), np.int8)
    for k, p in enumerate(rows):
        taken = ((mine > p) & (mine <= p + W)).any()
        attacked = ((opp_att >= p - R) & (opp_att <= p + R)).any() and near[p - 1]
        codes[k] = 2 if taken else (1 if attacked else 0)
    return rows, codes


if __name__ == "__main__":
    vocab = torch.load("runs/modal/v5-512x8-r6-f25-16000/ckpt-015500.pt", map_location="cpu", weights_only=False)["vocab"]
    for spec in sys.argv[1:]:
        name, set_dir, run_filter = spec.split(":")
        man = [m for m in json.load(open(f"{set_dir}/manifest.json"))["matches"] if run_filter in m["run"]][:60]
        r, c, mins = t.Reader(), np.zeros(3), 0
        for m in man:
            f = Path(set_dir) / m["file"]
            rec = v5.record_from_npz(r.read({"path": str(f), "name": f.name, "offset": 0, "size": f.stat().st_size}), vocab)
            j = t.labelled_view(rec)
            _, codes = dodge_outcomes(rec["mask"].astype(np.int64), rec["ff"][..., 5].astype(np.float64),
                                      rec["ff"][..., 1].astype(np.float64), rec["ff"][..., 2].astype(np.float64), j)
            c += np.bincount(codes, minlength=3)
            mins += m["minutes"]
        n = c.sum()
        print(f"{name:10s} dodges/min {n / mins:5.1f}  good {c[1] / n:.0%}  bad {c[2] / n:.0%}  neutral {c[0] / n:.0%}")
