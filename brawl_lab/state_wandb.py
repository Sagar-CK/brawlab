"""Attach results that are computed on the Mac to a W&B training run (project brawl-lab): a closed-loop arena
evaluation (brawl_lab.state_arena report.json) and, for DAgger runs, the collected data (brawl_lab.state_dagger
manifests). Only numbers and the report file are sent; no match data.

Summary keys: <key>/win_rate, <key>/wins, <key>/matches, <key>/<Level>/{win_rate, wins, matches, damage_dealt,
damage_taken, stocks_taken, stocks_lost, self_destruct_share}, plus <key>/hard_plus/* over Hard, Extreme and Chosen,
and data/<manifest name>/{matches, hours, agreement}.

Usage: python -m brawl_lab.state_wandb v5-512x8-dagger-r1 --report runs/arena/eval-v5-512x8-dagger-r1/report.json \
           [--data data/state/dagger/r1/manifest.json] [--key arena]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HARD_PLUS = ("Hard", "Extreme", "Chosen")


def eval_summary(report, key):
    out = {}
    o = report["overall"]
    out.update({f"{key}/win_rate": o["win_rate"], f"{key}/wins": o["wins"], f"{key}/matches": o["matches"],
                f"{key}/self_destruct_share": o["self_destruct_share"]})
    for level, s in report["by_level"].items():
        for k in ("win_rate", "wins", "matches", "damage_dealt", "damage_taken", "stocks_taken", "stocks_lost",
                  "self_destruct_share", "seconds"):
            out[f"{key}/{level}/{k}"] = s.get(k)
    rows = [r for r in report["matches"] if "error" not in r and r.get("complete")]
    hard = [r for r in rows if {6: "Hard", 7: "Extreme", 8: "Chosen"}.get(r["level"]) in HARD_PLUS]
    if hard:
        minutes = sum(r["seconds"] for r in hard) / 60
        out.update({f"{key}/hard_plus/wins": sum(r["outcome"] == "win" for r in hard),
                    f"{key}/hard_plus/matches": len(hard),
                    f"{key}/hard_plus/win_rate": sum(r["outcome"] == "win" for r in hard) / len(hard),
                    f"{key}/hard_plus/damage_dealt_per_min": sum(r["damage_dealt"] for r in hard) / minutes,
                    f"{key}/hard_plus/damage_taken_per_min": sum(r["damage_taken"] for r in hard) / minutes,
                    f"{key}/hard_plus/stocks_taken": sum(r["stocks_taken"] for r in hard)})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_name", help="W&B run name (the training run's --name)")
    parser.add_argument("--report", type=Path, help="state_arena report.json")
    parser.add_argument("--key", default="arena", help="Summary key prefix for the evaluation")
    parser.add_argument("--data", type=Path, nargs="*", default=[], help="state_dagger manifests used by this run")
    parser.add_argument("--project", default="brawl-lab")
    parser.add_argument("--entity", default=None, help="W&B entity (default: your default entity)")
    args = parser.parse_args()
    import wandb
    api = wandb.Api()
    runs = sorted(api.runs(f"{args.entity or api.default_entity}/{args.project}", filters={"display_name": args.run_name}),
                  key=lambda r: r.created_at)
    if not runs:
        raise SystemExit(f"no W&B run named {args.run_name}")
    run = runs[-1]
    summary = {}
    if args.report:
        report = json.loads(args.report.read_text())
        summary.update(eval_summary(report, args.key))
        summary[f"{args.key}/report"] = str(args.report)
        run.upload_file(str(args.report), root=str(args.report.parent.parent))
    for m in args.data:
        s = json.loads(m.read_text())["summary"]
        name = m.parent.name
        summary.update({f"data/{name}/matches": s["matches"], f"data/{name}/hours": sum(s["hours"].values())})
        for mode, v in s["by_mode"].items():
            summary[f"data/{name}/{mode}_agreement"] = v["agreement"]
    for k, v in summary.items():
        run.summary[k] = v
    run.summary.update()
    print(json.dumps({"run": run.url, **{k: v for k, v in summary.items() if "/" in k and k.count("/") <= 2}}, indent=1))


if __name__ == "__main__":
    main()
