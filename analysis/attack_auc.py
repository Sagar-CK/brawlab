"""Does a policy tell good attack moments from bad ones? On the val split of an outcome set (brawl_lab.state_outcome),
the head-1 probability of starting an attack at the tick before each labelled press: its mean before presses that
landed first and before presses that were hit first, and the AUC of telling the two apart (0.5 = no idea).

Usage: nice .venv/bin/python analysis/attack_auc.py CKPT [CKPT ...] [--set data/state/dagger/outcome-1k] [--per-match 8]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from brawl_lab import state_v5 as v5
from brawl_lab import train_v5 as t


def auc(pos, neg):
    """P(a random good score > a random bad score), ties half."""
    s = np.concatenate([pos, neg])
    ranks = s.argsort().argsort().astype(np.float64) + 1
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    ranks = np.bincount(inv, ranks) / counts  # average ranks of ties
    r = ranks[inv][:len(pos)].sum()
    return (r - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main():
    args = sys.argv[1:]
    opts = {"--set": "data/state/dagger/outcome-1k", "--per-match": "8"}
    for k in list(opts):
        if k in args:
            i = args.index(k)
            opts[k] = args[i + 1]
            del args[i:i + 2]
    torch.set_num_threads(6)
    entries = t.load_manifest(Path(opts["--set"]) / "manifest.json", "val")
    per = int(opts["--per-match"])
    seq, chunk = 512, 4
    for path in args:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        c = ck["config"]
        model = v5.Policy(len(ck["vocab"]["legends"]), len(ck["vocab"]["stages"]), c["width"], c["layers"], c["heads"],
                          c["window"], c["chunk"]).eval()
        model.load_state_dict(ck["model"])
        reader, good, bad = t.Reader(), [], []
        chunks = []
        for e in entries:
            rec = v5.record_from_npz(reader.read(e), ck["vocab"])
            n = len(rec["ff"]) - (seq + chunk)
            view = t.labelled_view(rec)
            if n <= 0 or view is None:
                continue
            for k in range(per):
                chunks.append(t.make_chunk(rec, int(n * (k + 0.5) / per), seq + chunk, view))
        with torch.no_grad():
            for i in range(0, len(chunks), 16):
                inputs, y, current, scored = t.split_batch(t.stack(chunks[i:i + 16], seq), seq, chunk, c["window"], "cpu")
                logits = model(inputs)[:, :, 0].float()
                o = inputs["outcome"][:, 1:1 + seq]
                pick = (o > 0) & scored
                start = t.attack_starts("cpu")[current[pick]]
                lg = logits[pick]
                logp = torch.logsumexp(lg.masked_fill(~start, -float("inf")), -1) - torch.logsumexp(lg, -1)
                kind = o[pick].numpy()
                good.append(logp[kind == 1].numpy())
                bad.append(logp[kind == 2].numpy())
        g, b = np.concatenate(good), np.concatenate(bad)
        print(json.dumps({"ckpt": path, "good": len(g), "bad": len(b), "p_start_good": round(float(np.exp(g).mean()), 4),
                          "p_start_bad": round(float(np.exp(b).mean()), 4), "auc": round(float(auc(g, b)), 4)}),
              flush=True)


if __name__ == "__main__":
    main()
