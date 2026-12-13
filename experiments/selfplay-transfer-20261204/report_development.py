"""Audit the self-play development run and compare its 70 games with the archived policies."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from collect import sha
from development import ARM, CONFIG, SCHEDULE
from report import HERE, ROOT, RUN, arm_summary, check_player, load, read, score, state_v6, vector

PARENT = ROOT / "runs/ppo4096-dev-20261204/ppo4096"
STUDY = ROOT / "experiments/ppo-bots-20261128/study.json"
IMITATION = ROOT / "figures/data/ppo-development.csv"
METRICS = ["match_points", "damage_dealt", "damage_taken", "net_damage", "stock_margin"]
KEYS = ("outcome", "match_points", "damage_dealt", "damage_taken", "stocks_taken", "stocks_lost", "seconds")


def identity(r):
    return r["setup_id"], int(r["policy_slot"])


def recordings(folder, entries, digest, weights, parent_lanes=None):
    assert read(folder/"complete.json") == dict(games=70, checkpoint_sha256=digest, schedule_sha256=SCHEDULE)
    rows, lanes = {}, {}
    if parent_lanes is not None:
        hashes = sorted(folder.glob("final-*/archive-sha256.json"))
        assert len(hashes) == 9
        for file in hashes:
            assert all(sha(file.parent / name) == expected for name,expected in read(file).items())
    for group in sorted(folder.glob("final-*/diagnostics/rolling/result.json")):
        for row in read(group)["matches"]:
            key = identity(row)
            assert key in entries and key not in rows
            lane = group.parent / row["file"].split("-m")[0]
            accepted = read(lane / "accepted.json")
            header = lane / "matches" / row["file"]
            h, raw = load(header)
            entry = entries[key]
            assert accepted["row"] == row and accepted["checkpoint"] == digest
            assert h["config"]["entry"] == entry and not h.get("self_play") and row["level"] == entry["opponent_level"]
            fresh = score(header)
            assert fresh["complete"] and fresh["benchmark_valid"] and fresh["applied_match"] == 1
            assert all(fresh[k] == row[k] for k in KEYS if k != "seconds")
            if parent_lanes is not None:
                assert lane.name == parent_lanes[key].name
                for f in ("warp.json", "autoplay.json"):
                    assert (lane/f).read_bytes() == (parent_lanes[key]/f).read_bytes()
            raw = raw[raw["t"] >= h["result"]["match_start"]]
            ticks = raw["t"].astype("int64") - h["result"]["match_start"]
            packed = lane/"parity-recordings"/header.with_suffix(".npz").name
            rec = state_v6.record_from_npz(packed, weights["vocab"], weights["assets"], first_four_powers=True)
            check_player(header.with_suffix(".policy.npz"),key[1],entry["policy_rng_seed"],digest,raw,h,rec,ticks)
            lanes[key] = lane
            rows[key] = {**{k: row[k] for k in KEYS}, "level": row["level"]}
    assert set(rows) == set(entries)
    return rows, lanes


def imitation_rows(entries):
    with IMITATION.open() as file:
        source = [r for r in csv.DictReader(file) if r["training_games"] == "0"]
    assert len(source) == 70
    rows = {identity(r): dict(outcome=r["outcome"], level=int(r["level"]),
                              **{k:float(r[k]) for k in KEYS if k != "outcome"}) for r in source}
    assert rows.keys() == entries.keys() and all(r["level"] == entries[k]["opponent_level"] for k,r in rows.items())
    assert arm_summary(rows)["match_points"] == 38.5
    return rows


def compare(child, ref):
    # Each resampled unit contains the same two slots for the challenger and the reference.
    by_level = {}
    for key in sorted(child):
        row, other = child[key], ref[key]
        assert row["level"] == other["level"]
        a = np.array([row["match_points"],row["damage_dealt"],row["damage_taken"],*vector(row)[1:]])
        b = np.array([other["match_points"],other["damage_dealt"],other["damage_taken"],*vector(other)[1:]])
        pair = by_level.setdefault(row["level"], {}).setdefault(key[0], {})
        pair[key[1]] = a-b
    rng = np.random.default_rng(20261204)
    samples, estimates = [], []
    for pairs in by_level.values():
        assert len(pairs) == 5 and all(set(pair) == {0,1} for pair in pairs.values())
        block = np.stack([pair[0]+pair[1] for pair in pairs.values()])
        samples.append(block[rng.integers(5,size=(50_000,5))].sum(axis=1))
        estimates.append(block.sum(axis=0))
    # Match points are totals for the comparison. Damage and stock margins are per game.
    games = len(child)
    scale = np.array([1,games,games,games,games])
    observed = np.sum(estimates,axis=0)/scale
    low, high = np.quantile(np.sum(samples,axis=0)/scale,[.025,.975],axis=0)
    return {k:dict(change=float(v),low=float(lo),high=float(hi)) for k,v,lo,hi in zip(METRICS,observed,low,high)}


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions to run the recording audit")
    schedule = read(STUDY)["evaluation"]
    assert hashlib.sha256((json.dumps(schedule,indent=2)+"\n").encode()).hexdigest() == SCHEDULE
    entries = {identity(r):r for r in schedule}
    assert len(entries)==70 and sorted(Counter(r["opponent_level"] for r in entries.values()).values())==[10]*7
    assert read(PARENT.parent/"config.json")["schedule_and_config_sha256"] == CONFIG
    plan = read(HERE/"schedule.json")
    parent_path = ROOT/"runs/ppo-bots-20261128/round-512/policy.pt"
    child_path = ROOT/"runs/selfplay-256-20261203/update-32/policy.pt"
    assert sha(parent_path)==plan["parent"] and sha(child_path)==plan["child"]
    weights=torch.load(parent_path,map_location="cpu",weights_only=True,mmap=True)
    parent, lanes = recordings(PARENT,entries,plan["parent"],weights)
    after,_ = recordings(RUN/ARM/"games",entries,plan["child"],weights,lanes)
    refs = {"ppo4096":parent,"imitation":imitation_rows(entries)}
    all_arms = {**refs,"selfplay":after}
    assert arm_summary(parent)["match_points"]==67
    out = RUN/ARM
    summary = dict(schedule_sha256=SCHEDULE, setup_pairs=35,
                   arms={label:arm_summary(rs) for label,rs in all_arms.items()},
                   per_level={label:{level:arm_summary({k:r for k,r in rs.items() if r["level"]==level})
                                    for level in sorted({r["level"] for r in rs.values()})} for label,rs in all_arms.items()},
                   selfplay_minus={label:compare(after,rs) for label,rs in refs.items()},
                   selfplay_minus_by_level={
                       label: {
                           level: compare({k:r for k,r in after.items() if r["level"]==level}, rs)
                           for level in sorted({r["level"] for r in after.values()})
                       }
                       for label,rs in refs.items()
                   })
    with (out/"matches.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,["checkpoint","setup_id","policy_slot","level",*KEYS])
        writer.writeheader()
        for label,rows in all_arms.items():
            for (setup,slot),row in sorted(rows.items()):
                writer.writerow(dict(checkpoint=label,setup_id=setup,policy_slot=slot,**row))
    (out/"review.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary["selfplay_minus"],indent=2))


if __name__=="__main__":
    main()
