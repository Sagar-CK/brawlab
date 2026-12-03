"""A manifest of only the matches that have given columns, optionally with slim copies for uploading.

The slim copies keep the state and just the brawl_lab.state_fields columns (COLUMNS and EXTRA_COLUMNS), about half
the size, which is all inputs v3/v4 need. Splits stay as in the source manifest (hash of the file name).

Usage: python -m brawl_lab.state_subset data/state/collector-manifest.json data/state/v4-manifest.json \
           --require X:held_kind B:_-g4W [--slim-dir data/state/collector-v4]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .state_fields import COLUMNS, EXTRA_COLUMNS

TICK_HOURS = 16 / 3.6e6


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--require", nargs="+", default=["X:held_kind", "B:_-g4W"])
    parser.add_argument("--slim-dir", type=Path)
    args = parser.parse_args()
    files = json.loads(args.manifest.read_text())["summary"]["files"]
    keep_cols = list(dict.fromkeys([*COLUMNS.values(), *EXTRA_COLUMNS.values()]))
    if args.slim_dir:
        args.slim_dir.mkdir(parents=True, exist_ok=True)
    out = {s: [] for s in files}
    hours = {s: 0.0 for s in files}
    matches = []
    for split, paths in files.items():
        for path in paths:
            with np.load(path, allow_pickle=False) as z:
                names = [str(n) for n in z["raw_fields"]]
                if not set(args.require) <= set(names):
                    continue
                ticks = len(z["t_ms"])
                target = path
                if args.slim_dir:
                    target = str(args.slim_dir / Path(path).name)
                    if not Path(target).exists():
                        keep = [names.index(c) for c in keep_cols if c in names]
                        np.savez_compressed(target, t_ms=z["t_ms"], fields=z["fields"], state=z["state"],
                                            raw=z["raw"][:, :, keep], raw_fields=np.array([names[i] for i in keep]),
                                            report=z["report"])
            out[split].append(target)
            hours[split] += ticks * TICK_HOURS
            matches.append({"file": target, "split": split, "ticks": ticks})
    summary = {"matches": len(matches), "hours": {s: round(h, 2) for s, h in hours.items()}, "files": out,
               "require": args.require, "source": str(args.manifest)}
    args.out.write_text(json.dumps({"summary": summary, "matches": matches}))
    print(json.dumps({k: summary[k] for k in ("matches", "hours")}))


if __name__ == "__main__":
    main()
