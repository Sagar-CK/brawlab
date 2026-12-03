"""Why does the fighter get hit? For every opening hit taken (no hit taken in the 500 ms before, so not a combo's
follow-up), what the fighter itself pressed in the 500 ms before it: an attack (Light/Heavy), a dodge, both or neither;
per minute, beside the opponent's opening hits on it per close attack. Same matches and usage as defense_analysis.py.

Usage: uv run python analysis/hit_context.py NAME=runs/arena/DIR [NAME=runs/dagger/DIR ...] [--max 300]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from defense_analysis import BIT, match, presses  # noqa: E402

WINDOW = 500 // 16


def summarize(paths, limit):
    n, minutes, kinds, combo = 0, 0.0, {"attack": 0, "dodge": 0, "both": 0, "neither": 0}, []
    for p in paths:
        if n >= limit:
            break
        try:
            m = match(p)
        except (OSError, KeyError, ValueError):
            continue
        if m is None:
            continue
        n += 1
        r, _ = m
        me = r["me"]
        minutes += r["minutes"]
        hits = np.nonzero(me["hit"])[0]
        attacks = np.union1d(presses(me["mask"], BIT["Light"]), presses(me["mask"], BIT["Heavy"]))
        dodges = presses(me["mask"], BIT["Dodge"])
        last = -10**9
        run = 0
        for h in hits:
            if h - last > WINDOW:  # an opening hit
                if run:
                    combo.append(run)
                run = 1
                a = ((attacks >= h - WINDOW) & (attacks < h)).any()
                d = ((dodges >= h - WINDOW) & (dodges < h)).any()
                kinds["both" if a and d else "attack" if a else "dodge" if d else "neither"] += 1
            else:
                run += 1
            last = h
        if run:
            combo.append(run)
    opening = sum(kinds.values())
    out = {"matches": n, "opening hits taken/min": round(opening / minutes, 1),
           "hits per opening (combo length)": round(float(np.mean(combo)), 2)}
    for k, v in kinds.items():
        out[f"  after own {k}"] = f"{v / minutes:.1f} ({v / opening:.0%})"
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
        results[name] = summarize(sorted(Path(path, "matches").glob("*.json")), limit)
    keys = list(next(iter(results.values())).keys())
    print(f"{'':34s}" + "".join(f"{n:>16s}" for n in results))
    for k in keys:
        print(f"{k:34s}" + "".join(f"{str(results[n][k]):>16s}" for n in results))


if __name__ == "__main__":
    main()
