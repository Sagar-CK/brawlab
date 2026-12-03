"""Compare arena evaluations that played the same schedule on the same copies (DAgger round 2: native E1-E3, 30 matches
per level against Hard, Extreme and Chosen, seed 0). Per level: wins as a percentage (count in brackets), damage dealt
and taken per match, stocks taken and lost per match; then each model against the first one (the baseline) on the
same matches: mean paired difference in wins, damage margin and stocks taken, with its standard error.

Usage: uv run python analysis/compare_r2.py [NAME=runs/arena/DIR ...]
A comma-separated list of folders (NAME=DIR1,DIR2,...) pools several schedules into one model's rows.
"""
import json
import sys
from pathlib import Path

import numpy as np

DEFAULT = ["baseline=runs/arena/native-v5-512x8", "dagger-r2=runs/arena/native-v5-512x8-dagger-r2",
           "control-r2=runs/arena/native-v5-512x8-control-r2", "control-r1=runs/arena/native-v5-512x8-control-r1"]
LEVELS = {6: "Hard", 7: "Extreme", 8: "Chosen"}


def rows(paths):
    out = {}
    for path in paths.split(","):
        report = json.loads((Path(path) / "report.json").read_text())
        out.update({(r["seed"], r["level"]): r for r in report["matches"] if "error" not in r and r.get("complete")})
    return out


def pct(wins, n):
    return f"{wins / n:.0%} ({wins} of {n})" if n else "-"


def paired(a, b, key):
    d = np.array([key(b[k]) - key(a[k]) for k in a if k in b], float)
    if len(d) < 2:
        return "-"
    return f"{d.mean():+.2f} (se {d.std(ddof=1) / np.sqrt(len(d)):.2f}, n {len(d)})"


def main():
    models = [a.split("=", 1) for a in (sys.argv[1:] or DEFAULT)]
    data = {name: rows(path) for name, path in models if all((Path(p) / "report.json").exists() for p in path.split(","))}
    missing = [name for name, _ in models if name not in data]
    if missing:
        print("no report yet:", ", ".join(missing))
    names = list(data)
    groups = [(LEVELS[lv], [lv]) for lv in LEVELS] + [("Hard and above", list(LEVELS))]

    print("\nWins")
    print(f"{'':<16}" + "".join(f"{n:>20}" for n in names))
    for label, lvs in groups:
        cells = []
        for n in names:
            rs = [r for r in data[n].values() if r["level"] in lvs]
            cells.append(pct(sum(r["outcome"] == "win" for r in rs), len(rs)))
        print(f"{label:<16}" + "".join(f"{c:>20}" for c in cells))

    print("\nPer match, Hard and above: damage dealt / taken, stocks taken / lost")
    for n in names:
        rs = [r for r in data[n].values() if r["level"] in LEVELS]
        m = lambda k: np.mean([r[k] for r in rs])
        print(f"{n:<16} damage {m('damage_dealt'):6.0f} / {m('damage_taken'):6.0f}   stocks {m('stocks_taken'):.2f} / {m('stocks_lost'):.2f}"
              f"   self-destructs {m('self_destructs'):.2f}   input changes per s {m('input_changes_per_s'):.1f}")

    if len(names) > 1:
        base = names[0]
        print(f"\nAgainst {base} on the same matches, Hard and above (mean difference per match)")
        for n in names[1:]:
            a = {k: v for k, v in data[base].items() if v["level"] in LEVELS}
            b = {k: v for k, v in data[n].items() if v["level"] in LEVELS}
            print(f"{n:<16} wins {paired(a, b, lambda r: r['outcome'] == 'win')}   "
                  f"damage margin {paired(a, b, lambda r: r['damage_dealt'] - r['damage_taken'])}   "
                  f"stocks taken {paired(a, b, lambda r: r['stocks_taken'])}")
        for i, n in enumerate(names[1:], 1):
            for m in names[i + 1:]:
                a = {k: v for k, v in data[n].items() if v["level"] in LEVELS}
                b = {k: v for k, v in data[m].items() if v["level"] in LEVELS}
                print(f"{m} against {n}: wins {paired(a, b, lambda r: r['outcome'] == 'win')}   "
                      f"damage margin {paired(a, b, lambda r: r['damage_dealt'] - r['damage_taken'])}   "
                      f"stocks taken {paired(a, b, lambda r: r['stocks_taken'])}")


if __name__ == "__main__":
    main()
