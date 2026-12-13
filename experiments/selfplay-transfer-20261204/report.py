"""Verify both frozen policies, re-score each recording, then resample the paired setups."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RUN=ROOT/"runs"/HERE.name
sys.path[:0]=[str(ROOT),str(HERE.parent/"ppo4096-followup-20261202")]
from audit_selfplay import check_player
from brawl_lab import state_v6
from brawl_lab.state_arena import score
from brawl_lab.state_render import load
from collect import sha
from run import PLAN_SHA, TASKS


def read(p):
    return json.loads(p.read_bytes())


def audit():
    assert __debug__ and sha(HERE/"schedule.json")==PLAN_SHA
    plan=read(HERE/"schedule.json")
    parent=ROOT/"runs/ppo-bots-20261128/round-512/policy.pt"
    child=ROOT/"runs/selfplay-256-20261203/update-32/policy.pt"
    assert sha(parent)==plan["parent"] and sha(child)==plan["child"]
    weights=torch.load(parent,map_location="cpu",weights_only=True,mmap=True)
    seen={}
    for task in TASKS:
        group=task.split("-")[0]
        cp=plan["parent" if task.endswith("ppo4096") else "child"]
        folder=RUN/task/"games"
        seen[task] = audit_series(folder, plan["suites"][group], cp, weights,
                                  opponent=plan["parent"] if task=="duel" else None)
    return seen


def audit_series(folder, fixtures, cp, weights, *, opponent=None):
    entries={(e["setup_id"],e["policy_slot"]):e for e in fixtures}
    assert len(entries)==len(fixtures)
    marker=read(folder/"complete.json")
    assert (marker["games"],marker["checkpoint_sha256"])==(len(entries),cp)
    schedule_bytes = (json.dumps(fixtures, indent=2) + "\n").encode()
    assert marker["schedule_sha256"] == hashlib.sha256(schedule_bytes).hexdigest()
    rows={}
    for manifest in sorted(folder.glob("final-*/archive-sha256.json")):
        assert all(sha(manifest.parent/f)==h for f,h in read(manifest).items())
        rolling=manifest.parent/"diagnostics/rolling"
        for r in read(rolling/"result.json")["matches"]:
            key=(r["setup_id"],r["policy_slot"])
            assert key in entries and key not in rows
            e=entries[key]
            lane=rolling/r["file"].split("-m")[0]
            accepted=read(lane/"accepted.json")
            assert accepted["checkpoint"]==cp and accepted["row"]==r
            header=lane/"matches"/r["file"]
            h,raw=load(header)
            assert h["config"]["entry"]==e and bool(h.get("self_play"))==(opponent is not None)
            sr=score(header)
            assert sr["complete"] and sr["benchmark_valid"] and sr["applied_match"]==1
            assert all(sr[k]==r[k] for k in ("outcome","stocks_taken","stocks_lost","damage_dealt","damage_taken","match_points"))
            raw=raw[raw["t"]>=h["result"]["match_start"]]
            ticks=raw["t"].astype("int64")-h["result"]["match_start"]
            packed=lane/"parity-recordings"/header.with_suffix(".npz").name
            rec=state_v6.record_from_npz(packed,weights["vocab"],weights["assets"],first_four_powers=True)
            slot=key[1]
            check_player(header.with_suffix(".policy.npz"),slot,e["policy_rng_seed"],cp,raw,h,rec,ticks)
            if opponent is not None:
                other=header.with_suffix(".policy.opponent.npz")
                proof=read(lane/"opponent-parity.json")
                assert proof["sha256"]==sha(other) and proof["policy_sha256"]==opponent
                count=check_player(other,1-slot,e["opponent_rng_seed"],opponent,raw,h,rec,ticks)
                assert proof["observation_samples"]==count and proof["applied"]==len(ticks)-1
            rows[key]={k:r[k] for k in ("setup_id","policy_slot","outcome","match_points","damage_dealt","damage_taken","stocks_taken","stocks_lost","seconds")}
    assert rows.keys()==entries.keys()
    return rows


def vector(row):
    return [row["match_points"], row["damage_dealt"]-row["damage_taken"], row["stocks_taken"]-row["stocks_lost"]]


def arm_summary(games):
    rows = list(games.values())
    wins, draws, losses = (sum(r["outcome"] == outcome for r in rows) for outcome in ("win", "draw", "loss"))
    points = sum(r["match_points"] for r in rows)
    assert len(rows) == wins + draws + losses and points == wins + .5 * draws
    per_game = {k: sum(r[k] for r in rows) / len(rows) for k in ("damage_dealt", "damage_taken", "stocks_taken", "stocks_lost")}
    per_game["net_damage"] = per_game["damage_dealt"] - per_game["damage_taken"]
    per_game["stock_margin"] = per_game["stocks_taken"] - per_game["stocks_lost"]
    per_game["match_points"] = points / len(rows)
    return dict(games=len(rows), wins=wins, draws=draws, losses=losses, match_points=points,
                stocks_taken=sum(r["stocks_taken"] for r in rows), stocks_lost=sum(r["stocks_lost"] for r in rows),
                per_game=per_game, means=np.mean([vector(r) for r in rows], axis=0).tolist())


def compare(seen, *, parent_arm="ppo4096", child_arm="selfplay"):
    output={}
    rng=np.random.default_rng(20261204)
    for test in ("duel","dummy","chosen"):
        child=seen["duel" if test=="duel" else test+"-"+child_arm]
        keys=sorted(child)
        scores=np.array([vector(child[k]) for k in keys])
        if test=="duel":
            # Head-to-head: compare points to 0.5 and damage and stocks to even.
            reference=np.tile([.5,0,0],(len(keys),1))
        else:
            reference=np.array([vector(seen[test+"-"+parent_arm][k]) for k in keys])
        assert all(a[0]==b[0] and (a[1],b[1])==(0,1) for a,b in zip(keys[::2],keys[1::2]))
        diffs=(scores-reference).reshape(-1,2,3).mean(axis=1)
        draws=rng.integers(len(diffs),size=(50_000,len(diffs)))
        lo,hi=np.quantile(diffs[draws].mean(axis=1),[.025,.975],axis=0)
        output[test]=dict(setups=len(diffs),metrics=["points_per_game","net_damage","stock_margin"],
                          delta=diffs.mean(axis=0).tolist(),lo=lo.tolist(),hi=hi.tolist())
    return output


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    results=audit()
    with (RUN/"matches.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,["task",*next(iter(results["duel"].values()))])
        writer.writeheader()
        for task,games in results.items():
            writer.writerows(dict(task=task,**r) for r in games.values())
    summary=dict(plan_sha256=PLAN_SHA, arms={t:arm_summary(rows) for t,rows in results.items()},
                 comparisons=compare(results))
    (RUN/"review.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
