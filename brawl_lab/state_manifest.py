"""Index converted matches and assign whole-match splits.

Each match goes to train, val or test by a hash of its file name, so a match never spans splits
and adding matches never moves existing ones. Usage:
  python -m brawl_lab.state_manifest data/state --out data/state/manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def split_of(name, val_percent=5, test_percent=5):
    bucket = int(hashlib.sha1(name.encode()).hexdigest(), 16) % 100
    if bucket < test_percent:
        return "test"
    if bucket < test_percent + val_percent:
        return "val"
    return "train"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--val-percent", type=int, default=5)
    parser.add_argument("--test-percent", type=int, default=5)
    args = parser.parse_args()
    matches, totals = [], {"train": 0, "val": 0, "test": 0}
    for path in sorted(args.directory.rglob("*.npz")):
        with np.load(path, allow_pickle=False) as z:
            ticks = int(len(z["t_ms"]))
            report = json.loads(str(z["report"])) if "report" in z else {}
        split = split_of(path.name, args.val_percent, args.test_percent)
        totals[split] += ticks
        matches.append({"file": str(path), "ticks": ticks, "minutes": round(ticks * 16 / 60000, 2), "split": split,
                        **{k: report[k] for k in ("replay_name", "entities", "difficulty", "stage", "input_match_fraction")
                           if k in report}})
    summary = {"matches": len(matches), "hours": {k: round(v * 16 / 3.6e6, 2) for k, v in totals.items()},
               "files": {s: [m["file"] for m in matches if m["split"] == s] for s in totals}}
    args.out.write_text(json.dumps({"summary": summary, "matches": matches}, indent=1))
    print(json.dumps({"matches": summary["matches"], "hours": summary["hours"]}))


if __name__ == "__main__":
    main()
