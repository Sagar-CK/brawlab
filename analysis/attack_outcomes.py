"""What follows the fighter's attack presses within 500 ms: it lands a hit first, it is hit first, or neither (the
labels of brawl_lab.state_outcome). Same matches and usage as defense_analysis.py.

Usage: uv run python analysis/attack_outcomes.py NAME=runs/arena/DIR [NAME=runs/dagger/DIR ...] [--max 300]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from defense_analysis import match  # noqa: E402

from brawl_lab.state_outcome import outcomes  # noqa: E402


def summarize(paths, limit):
    n, minutes, codes = 0, 0.0, []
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
        minutes += r["minutes"]
        held = np.stack([r["me"]["mask"], r["opp"]["mask"]], 1)
        damage = np.cumsum(np.stack([r["me"]["hit"], r["opp"]["hit"]], 1), 0)  # rises exactly where a hit lands
        codes.append(outcomes(held, damage, 0)[1])
    c = np.concatenate(codes)
    return {"matches": n, "attack presses/min": round(len(c) / minutes, 1),
            "lands first": f"{(c == 1).mean():.0%}", "hit first": f"{(c == 2).mean():.0%}",
            "neither": f"{(c == 0).mean():.0%}"}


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
