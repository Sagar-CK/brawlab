"""Learning curve table from state-policy runs: best held-out score against hours of training matches.

Usage: python -m brawl_lab.state_curve runs/state-policy-v1-*h [--out curve.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = []
    for run in args.runs:
        path = run / "metrics.json"
        if not path.exists():
            continue
        m = json.loads(path.read_text())
        best, last = m["best"], m["history"][-1]
        rows.append({"run": run.name, "hours": round(m["train_hours"], 1), "matches": m["train_matches"],
                     "best_step": best["step"], "best_loss": round(best["loss"], 4), "last_loss": round(last["loss"], 4),
                     "accuracy": round(best["accuracy"], 4), "change_accuracy": round(best["change_accuracy"], 4),
                     "repeat_baseline": round(best["baseline_repeat_accuracy"], 4)})
    rows.sort(key=lambda r: r["hours"])
    print(f"{'hours':>7} {'matches':>7} {'best step':>9} {'best loss':>9} {'last loss':>9} {'acc':>7} {'change acc':>10} {'repeat':>7}")
    for r in rows:
        print(f"{r['hours']:>7} {r['matches']:>7} {r['best_step']:>9} {r['best_loss']:>9} {r['last_loss']:>9} "
              f"{r['accuracy']:>7} {r['change_accuracy']:>10} {r['repeat_baseline']:>7}")
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
