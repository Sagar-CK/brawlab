"""Where does the policy lose the defensive game? The policy fighter (entity 0) against the same bots, beside the
teacher (the Chosen bot itself, --reference matches) on the same levels. Per run: input presses per minute, hits taken
per minute and their size, how a fighter answers the opponent's attack presses (dodge or jump within 250 ms, hit
within 500 ms), distance to the opponent, and how much damage each hit dealt.

Usage: uv run python analysis/defense_analysis.py NAME=runs/arena/DIR [NAME=runs/dagger/DIR ...] [--max 300]
"""
import json
import sys
import zlib
from pathlib import Path

import numpy as np

from brawl_lab.collector_dataset import record_dtype
from brawl_lab.state_arena import complete

FLAGS = ['AimUp', 'Drop', 'MoveLeft', 'MoveRight', 'Jump', 'Neutral', 'Heavy', 'Light', 'Dodge', 'PickUpThrow']
BIT = {n: i for i, n in enumerate(FLAGS)}


def match(header_path):
    h = json.loads(header_path.read_text())
    if not complete(h) or h["config"]["difficulty"][1] not in (6, 7, 8):
        return None
    res, ids, alias = h["result"], h["entity_ids"], h["layout"]["aliases"]
    rec = np.frombuffer(zlib.decompress(header_path.with_name(header_path.name[:-5] + ".bin.z").read_bytes()),
                        dtype=record_dtype(h))
    rec = rec[rec["t"] >= res["match_start"]]
    t = rec["t"].astype(np.int64) - res["match_start"]

    def col(e, name):
        return rec[f"e{e}_{alias[name]}"].astype(np.float64)

    out = {"minutes": len(rec) * 16 / 60000}
    for side, e in (("me", ids[0]), ("opp", ids[1])):
        mask = col(e, "input_mask").astype(np.int64) & 1023
        dmg = col(e, "damage")
        d = np.diff(dmg, prepend=dmg[0])
        hit = d > 0
        out[side] = {"mask": mask, "hit": hit, "hit_size": d[hit], "x": col(e, "x"), "y": col(e, "y"),
                     "life": col(e, "life_state")}
    return out, t


def presses(mask, bit):
    on = (mask >> bit) & 1
    return np.nonzero((on[1:] == 1) & (on[:-1] == 0))[0] + 1


def summarize(name, paths, limit):
    rows, n = [], 0
    for p in paths:
        if n >= limit:
            break
        try:
            m = match(p)
        except (OSError, KeyError, ValueError, zlib.error):
            continue
        if m is None:
            continue
        n += 1
        rows.append(m)
    mins = sum(r[0]["minutes"] for r in rows)
    out = {"matches": n, "minutes": round(mins, 1)}
    for f in ("Light", "Heavy", "Dodge", "Jump"):
        out[f"{f.lower()} presses/min"] = round(sum(len(presses(r[0]["me"]["mask"], BIT[f])) for r in rows) / mins, 1)
    hits_taken = np.concatenate([r[0]["me"]["hit_size"] for r in rows])
    hits_dealt = np.concatenate([r[0]["opp"]["hit_size"] for r in rows])
    out["hits taken/min"] = round(len(hits_taken) / mins, 1)
    out["damage per hit taken"] = round(float(hits_taken.mean()), 1)
    out["hits dealt/min"] = round(len(hits_dealt) / mins, 1)
    out["damage per hit dealt"] = round(float(hits_dealt.mean()), 1)
    # answers to the opponent's attack presses
    answered, punished, total = 0, 0, 0
    reaction = []
    for r, t in rows:
        me, opp = r["me"], r["opp"]
        attacks = np.union1d(presses(opp["mask"], BIT["Light"]), presses(opp["mask"], BIT["Heavy"]))
        dodge = np.union1d(presses(me["mask"], BIT["Dodge"]), presses(me["mask"], BIT["Jump"]))
        near = np.hypot(me["x"] - opp["x"], me["y"] - opp["y"])
        for a in attacks:
            if near[a] > 400:  # only attacks thrown close by
                continue
            total += 1
            j = np.searchsorted(dodge, a)
            if j < len(dodge) and dodge[j] - a <= 250 // 16:
                answered += 1
                reaction.append((dodge[j] - a) * 16)
            punished += bool(me["hit"][a:a + 500 // 16].any())
    out["close attacks faced/min"] = round(total / mins, 1)
    out["answered by dodge/jump in 250 ms"] = f"{answered / max(total, 1):.0%}"
    out["median answer ms"] = float(np.median(reaction)) if reaction else None
    out["hit within 500 ms"] = f"{punished / max(total, 1):.0%}"
    dist = np.concatenate([np.hypot(r["me"]["x"] - r["opp"]["x"], r["me"]["y"] - r["opp"]["y"]) for r, _ in rows])
    out["median distance"] = round(float(np.median(dist)))
    out["share of time within 300"] = f"{(dist < 300).mean():.0%}"
    return out


def main():
    args = sys.argv[1:]
    limit = 300
    if "--max" in args:
        k = args.index("--max")
        limit = int(args[k + 1])
        del args[k:k + 2]
    results = {}
    for spec in args:
        name, path = spec.split("=", 1)
        paths = sorted(Path(path, "matches").glob("*.json"))
        results[name] = summarize(name, paths, limit)
    keys = list(next(iter(results.values())).keys())
    print(f"{'':34s}" + "".join(f"{n:>16s}" for n in results))
    for k in keys:
        print(f"{k:34s}" + "".join(f"{str(results[n][k]):>16s}" for n in results))


if __name__ == "__main__":
    main()
