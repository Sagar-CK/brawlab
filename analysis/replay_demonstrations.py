"""Measure the contracted imitation training recordings, once per eligible teacher view."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from statistics import fmean

import numpy as np

from brawl_lab.replay_metrics import fight_metrics, stock_outcome

TRAIN_CONTRACT = "7041286e90cad27e02d91736a64ee031d47d49abb4df1b5e74a54cca017792fb"


def compressed_csv(path, rows):
    """Fix the gzip timestamp so a rebuild of the same data has the same SHA."""
    with path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as stream:
        with io.TextIOWrapper(stream, encoding="utf-8", newline="") as target:
            writer = None
            for row in rows:
                if writer is None:
                    writer = csv.DictWriter(target, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)


def measure(entry, folder):
    raw = (folder / entry["name"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise ValueError(f"Recording checksum failed: {entry['name']}")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        report = json.loads(str(z["report"]))
        state = z["state"]
        fields = list(z["fields"])
    ids = sorted(map(int, report["entities"]))
    if len(ids) != 2 or len(state) != entry["ticks"] or report["seed"] != entry["seed"]:
        raise ValueError(f"Recording identity mismatch: {entry['name']}")
    received = np.maximum(np.diff(state[:, :, fields.index("damage")].astype(float), axis=0), 0).sum(axis=0)
    deaths = [sum(int(ko[0]) == fighter for ko in report["ko_ms"]) for fighter in ids]
    winners = list(map(int, report["winners"]))
    if len(set(winners)) != len(winners) or not set(winners) <= set(ids):
        raise ValueError(f"Unknown winner: {entry['name']}")
    eliminated = state[-1, :, fields.index("life_state")] == 7
    rows = []
    for slot in entry["views"]:
        if int(report["difficulty"][str(ids[slot])]) != 8:
            raise ValueError(f"Non-teacher view: {entry['name']}")
        other = 1 - slot
        outcome = stock_outcome(eliminated[slot], eliminated[other], deaths[other], deaths[slot])
        rows.append(dict(recording=entry["name"], sha256=entry["sha256"], policy_slot=slot, seed=entry["seed"],
                         stage=report["stage"], declared_winner_slot=ids.index(winners[0]) if len(winners) == 1 else None,
                         opponent_level=entry["levels"][other], outcome=outcome,
                         damage_dealt=received[other], damage_taken=received[slot], stocks_taken=deaths[other],
                         stocks_lost=deaths[slot], seconds=len(state)*0.016, decision_median_ms=None,
                         **fight_metrics(outcome, deaths[other], deaths[slot], received[other], received[slot])))
    return rows


def summarize_views(path):
    groups = defaultdict(list)
    with gzip.open(path, "rt") as f:
        for row in csv.DictReader(f):
            for key in ("all", "stage", "opponent_level"):
                groups[key, row.get(key, "All")].append(row)
    with (path.parent / "demonstration-summary.csv").open("w", newline="") as f:
        writer = None
        for (key, value), rows in sorted(groups.items()):
            summary = dict(group_by=key, group=value, recordings=len({r["recording"] for r in rows}),
                           teacher_views=len(rows), wins=sum(r["outcome"] == "win" for r in rows),
                           draws=sum(r["outcome"] == "draw" for r in rows), losses=sum(r["outcome"] == "loss" for r in rows))
            for metric in ("clean_win", "close_game", "damage_dealt", "damage_taken", "net_damage", "stock_margin", "seconds"):
                summary[metric] = round(fmean(float(r[metric]) for r in rows), 6)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(summary), lineterminator="\n")
                writer.writeheader()
            writer.writerow(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("analysis/results/replay-metrics"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    contract = json.loads((args.archive_root / "experiments/size-pilot-20261115/data-contract.json").read_bytes())
    canonical = json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != TRAIN_CONTRACT:
        raise ValueError("Unexpected imitation contract")
    entries = [r for r in contract["matches"] if r["split"] == "train"]
    if len(entries) != 32417 or len({r["name"] for r in entries}) != len(entries):
        raise ValueError("Incomplete or duplicate training recordings")
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "demonstrations.csv.gz"
    temporary = target.with_suffix(".tmp")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        batches = pool.map(partial(measure, folder=args.archive_root / "data/state/collector-v3"), entries, chunksize=24)
        compressed_csv(temporary, (row for batch in batches for row in batch))
    temporary.replace(target)
    summarize_views(target)


if __name__ == "__main__":
    main()
