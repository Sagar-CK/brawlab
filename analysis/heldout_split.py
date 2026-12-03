"""Held-out bot-match loss of checkpoints, split by tick kind, on the validation chunks train_v5 uses for "extra"
(the control-1k val split: 64 matches by name hash, 4 chunks each, the labelled fighter). For checkpoints trained
before train_v5 reported loss_threat and loss_changed.

Usage: nice .venv/bin/python analysis/heldout_split.py CKPT [CKPT ...] [--device cpu]
"""
import json
import sys
from pathlib import Path

import torch

from brawl_lab import state_v5 as v5
from brawl_lab import train_v5 as t

KEYS = ("loss", "loss_timing", "loss_choice", "changed_share", "loss_changed", "change_accuracy", "threat_share",
        "loss_threat")


def main():
    args, device = sys.argv[1:], "cpu"
    if "--device" in args:
        k = args.index("--device")
        device = args[k + 1]
        del args[k:k + 2]
    torch.set_num_threads(4)
    entries = t.load_manifest(Path("data/state/dagger/control-1k/manifest.json"), "val")
    for path in args:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        c = ck["config"]
        model = v5.Policy(len(ck["vocab"]["legends"]), len(ck["vocab"]["stages"]), c["width"], c["layers"], c["heads"],
                          c["window"], c["chunk"]).to(device)
        model.load_state_dict(ck["model"])
        chunks = t.val_chunks(entries, ck["vocab"], 512, c["chunk"], 64, 4, labelled=True)
        m = t.evaluate(model, chunks, 512, c["chunk"], c["window"], device, None)
        print(json.dumps({"ckpt": path, **{k: round(m[k], 4) for k in KEYS}}), flush=True)


if __name__ == "__main__":
    main()
