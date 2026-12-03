"""Round 2 label fix check: test2-plain (policy, no labels), test2-clear0 (round 1 labels), test2-clear1 (fixed labels),
same 6 schedule entries on native copies. 1) the matches are identical tick by tick (labels never change the game);
2) label button rates and light-press trains, against the policy's own play and the bot's own play (r1-control).

Usage: uv run python analysis/check_clear.py [runs/dagger/test2-plain runs/dagger/test2-clear0 runs/dagger/test2-clear1]
"""
import glob
import json
import sys
import zlib
from pathlib import Path

import numpy as np

from brawl_lab.collector_dataset import record_dtype
from brawl_lab.state_arena import complete, read_expert

BITS = {"jump": 16, "heavy": 64, "light": 128, "dodge": 256, "throw": 512}
LIGHT = 128


def load(header):
    h = json.loads(Path(header).read_text())
    rec = np.frombuffer(zlib.decompress(Path(header[:-5] + ".bin.z").read_bytes()), dtype=record_dtype(h))
    return h, rec


def by_seed(run):
    out = {}
    for f in glob.glob(f"{run}/matches/*.json"):
        h = json.loads(Path(f).read_text())
        if complete(h) and Path(f[:-5] + ".bin.z").exists():  # skips launches torn down before the match
            out[h["config"].get("forced_seed")] = f
    return out


def trains(on, gap=2):
    """Presses of a button grouped while the gaps between them are at most `gap` ticks: presses per group."""
    idx = np.flatnonzero(on)
    if len(idx) == 0:
        return np.zeros(0, int)
    brk = np.flatnonzero(np.diff(idx) > gap)
    return np.concatenate([brk, [len(idx) - 1]]) - np.concatenate([[0], brk + 1]) + 1


def held_masks(header, entity=0):
    h, rec = load(header)
    rec = rec[rec["t"] >= h["result"]["match_start"]]
    return rec[f"e{h['entity_ids'][entity]}_{h['layout']['aliases']['input_mask']}"].astype(np.int64) & 1023


def rates(masks):
    return {k: float(np.mean((masks & v) != 0)) for k, v in BITS.items()}


def row(name, masks, n_matches):
    t = trains((masks & LIGHT) != 0)
    r = rates(masks)
    in_long = t[t > 2].sum() / max(t.sum(), 1)
    print(f"{name:<40} " + " ".join(f"{r[k]:6.2%}" for k in BITS)
          + f"   {np.median(t) if len(t) else 0:>4.0f} {t.mean() if len(t) else 0:>5.1f} {t.max() if len(t) else 0:>5d} {in_long:>6.0%}   ({n_matches} matches)")


def main():
    runs = sys.argv[1:] or ["runs/dagger/test2-plain", "runs/dagger/test2-clear0", "runs/dagger/test2-clear1"]
    seeds = [by_seed(r) for r in runs]
    common = sorted(set.intersection(*[set(s) for s in seeds]))
    print(f"matches in all runs: {len(common)} (per run: {[len(s) for s in seeds]})")

    print("\n1) identical matches (labels must not change the game): input masks, x, y, damage of both fighters")
    for seed in common:
        loaded = [load(s[seed]) for s in seeds]
        h0, r0 = loaded[0]
        al = h0["layout"]["aliases"]
        verdict = []
        for (h, r), run in zip(loaded[1:], runs[1:]):
            same = len(r) == len(r0)
            for col in ("input_mask", "x", "y", "damage"):
                for a, b in zip(h0["entity_ids"], h["entity_ids"]):
                    va, vb = r0[f"e{a}_{al[col]}"], r[f"e{b}_{h['layout']['aliases'][col]}"]
                    same &= len(va) == len(vb) and np.array_equal(va, vb, equal_nan=va.dtype.kind == "f")
            verdict.append(f"{Path(run).name}: {'identical' if same else 'DIFFERENT'}")
        print(f"   seed {seed} level {h0['config']['difficulty'][1]} ticks {len(r0)}: " + ", ".join(verdict))

    print("\n2) button rates per tick and light-press trains (presses with gaps of at most 2 ticks)")
    print(f"{'':<40} " + " ".join(f"{k:>6}" for k in BITS) + "   light trains: median mean  max  in 3+")
    plain = np.concatenate([held_masks(seeds[0][s]) for s in common])
    row("policy's own play (" + Path(runs[0]).name + ")", plain, len(common))
    for run, s in zip(runs[1:], seeds[1:]):
        xs, hdrs = [], []
        for seed in common:
            h = json.loads(Path(s[seed]).read_text())
            x = read_expert(s[seed][:-5] + ".expert.bin")
            xs.append(x[x["t"] >= h["result"]["match_start"]])
            hdrs.append(h["expert"])
        lab = np.concatenate([x["expert"] for x in xs]).astype(np.int64) & 1023
        app = np.concatenate([x["applied"] for x in xs]).astype(np.int64) & 1023
        row(f"labels, {Path(run).name}", lab, len(common))
        agree = float(np.mean(lab == app))
        cleared = sum(h.get("cleared", 0) for h in hdrs)
        minutes = len(lab) * 16 / 60000
        print(f"{'':<40} agreement with the policy {agree:.1%}; plans dropped {cleared} ({cleared / minutes:.0f} per minute);"
              f" errors {sum(h['errors'] for h in hdrs)}; clear setting {sorted({h.get('clear') for h in hdrs})}")
    own = sorted(glob.glob("runs/dagger/r1-control/matches/*.json"))
    own = [f for f in own if json.loads(Path(f).read_text())["config"]["difficulty"][1] in (6, 7, 8)][:60]
    row("bot's own play (r1-control, Chosen)", np.concatenate([held_masks(f) for f in own]), len(own))


if __name__ == "__main__":
    main()
