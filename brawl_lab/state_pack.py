"""Pack converted matches into memory-mapped arrays so training never loads the whole dataset.

Per split (train/val/test from a state_manifest file) it writes:
  features.npy   [N, D] float16, one row per tick per fighter view (own, opponent, difference)
  masks.npy      [N]    held input mask (10 bits) for that fighter
  ids.npy        [N, 5] int16, inputs v3 only: legend, opponent legend, stage, own move, opponent move
  sequences.json offsets and lengths of each fighter-in-a-match sequence, feature size, and for v3 the
                 legend/stage vocabulary (shared by every split)
Training samples windows straight from the files; the OS page cache keeps hot parts in memory.

Usage: python -m brawl_lab.state_pack data/state/collector-manifest.json data/packed/NEW [--inputs v3]
       [--root DIR]  (rewrites the manifest's file paths to DIR/<file name>, e.g. on a Modal volume)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import state_inputs
from .state_policy import features, load_match, views


def build_vocab(files):
    legends, stages = set(), set()
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["report"]))
        legends.update(meta.get("entities", {}).values())
        if meta.get("stage"):
            stages.add(meta["stage"])
    return {"legends": sorted(legends), "stages": sorted(stages)}


def sequences_of(path, inputs, vocab):
    if inputs in ("v3", "v4"):
        with np.load(path, allow_pickle=False) as z:
            return state_inputs.from_npz(z, vocab, inputs)
    fields, state, meta = load_match(path)
    order = sorted(meta.get("entities", {}), key=int)
    difficulty = [int(meta.get("difficulty", {}).get(k) or 0) for k in order] or None
    if difficulty is not None and len(difficulty) != state.shape[1]:
        difficulty = None
    return [(x, None, m) for x, m in views(*features(fields, state, difficulty))]


def pack(files, out_dir, inputs="v2", vocab=None):
    out_dir.mkdir(parents=True, exist_ok=False)
    sequences, total = [], 0
    for path in files:  # first pass: sizes
        z = np.load(path, allow_pickle=False)
        n = len(z["t_ms"])
        players = z["state"].shape[1]
        for p in range(players):
            sequences.append({"file": str(path), "player": p, "length": n, "offset": total})
            total += n
    feats = masks = ids = None
    position, dim = 0, None
    for path in files:
        for x, i, m in sequences_of(path, inputs, vocab):
            if feats is None:
                dim = x.shape[1]
                feats = np.lib.format.open_memmap(out_dir / "features.npy", mode="w+", dtype=np.float16, shape=(total, dim))
                masks = np.lib.format.open_memmap(out_dir / "masks.npy", mode="w+", dtype=np.uint16, shape=(total,))
                if i is not None:
                    ids = np.lib.format.open_memmap(out_dir / "ids.npy", mode="w+", dtype=np.int16, shape=(total, i.shape[1]))
            feats[position:position + len(x)] = x.astype(np.float16)
            masks[position:position + len(m)] = m.astype(np.uint16)
            if ids is not None:
                ids[position:position + len(i)] = i
            position += len(x)
    for array in (feats, masks, ids):
        if array is not None:
            array.flush()
    meta = {"dim": dim, "rows": total, "inputs": inputs, "sequences": sequences}
    if inputs in ("v3", "v4"):
        meta.update(vocab=vocab, id_columns=list(state_inputs.ID_COLUMNS), id_sizes=state_inputs.id_sizes(vocab))
    (out_dir / "sequences.json").write_text(json.dumps(meta))
    return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--inputs", choices=["v2", "v3", "v4"], default="v2")
    parser.add_argument("--root", type=Path, help="Directory holding the manifest's .npz files (by file name)")
    parser.add_argument("--limit", type=int, help="Only the first N files of each split (smoke tests)")
    args = parser.parse_args()
    files = json.loads(args.manifest.read_text())["summary"]["files"]
    if args.root:
        files = {s: [str(args.root / Path(f).name) for f in fs] for s, fs in files.items()}
    if args.limit:
        files = {s: fs[:args.limit] for s, fs in files.items()}
    vocab = build_vocab([f for s in args.splits for f in files.get(s, [])]) if args.inputs != "v2" else None
    report = {}
    for split in args.splits:
        if files.get(split):
            report[split] = pack(files[split], args.out / split, args.inputs, vocab)
    print(json.dumps({"rows": report, "vocab": {k: len(v) for k, v in (vocab or {}).items()}}))


if __name__ == "__main__":
    main()
