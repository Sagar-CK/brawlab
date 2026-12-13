"""Audit recordings and compare endpoints, keeping both fighter slots together."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
BANK_MATCHES_SHA = "8185bb7a273bd8e40d8fff4ec8e7b66dea91f5e6e31cf22e1fbcf7b4215415a6"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def summarize(rows):
    return {
        "games": len(rows),
        "wins": sum(r["outcome"]=="win" for r in rows),
        "draws": sum(r["outcome"]=="draw" for r in rows),
        "losses": sum(r["outcome"]=="loss" for r in rows),
        "match_points": sum(r["match_points"] for r in rows),
        "wins_by_three_lives": sum(r["stocks_taken"]-r["stocks_lost"] == 3 for r in rows),
        "stock_margin_per_game": sum(r["stocks_taken"]-r["stocks_lost"] for r in rows)/len(rows),
        "net_damage_per_game": sum(r["damage_dealt"]-r["damage_taken"] for r in rows)/len(rows),
    }


def vector(row):
    stock = row["stocks_taken"]-row["stocks_lost"]
    return np.array([row["match_points"],stock,row["damage_dealt"]-row["damage_taken"],float(stock==3)])


def intervals(later, earlier=None):
    # Shuffle setups within their difficulty, retaining both slots and both policies.
    rng = np.random.default_rng(101)
    total, draws = np.zeros(4), np.zeros((50000,4))
    if earlier is not None:
        assert later.keys() == earlier.keys()
    for level in sorted({r.get("level",0) for r in later.values()}):
        setups = sorted({s for (s,slot),r in later.items() if r.get("level",0)==level})
        assert len(setups)==50
        pairs = []
        for s in setups:
            a = vector(later[s,0])+vector(later[s,1])
            if earlier is not None:
                a -= vector(earlier[s,0])+vector(earlier[s,1])
            pairs.append(a)
        pairs = np.asarray(pairs)
        total += pairs.sum(axis=0)
        draws += pairs[rng.integers(50,size=(len(draws),50))].sum(axis=1)
    scale = np.array([1,len(later),len(later),1])
    values = np.vstack([total,np.quantile(draws,[.025,.975],axis=0)])/scale
    return {key:dict(zip(("estimate","low","high"),col.tolist())) for key,col in
            zip(("match_points","stock_margin_per_game","net_damage_per_game","wins_by_three_lives"),values.T)}


def bank(workspace, archive, plan, final):
    sys.path[:0] = [str(workspace/"experiments/final-test-20261130"),str(workspace)]
    from evaluate import schedule
    from report import audit
    entries = schedule(workspace/"experiments/size-pilot-20261115/final-bank.json")
    assert sha_json(entries)==plan["bank_schedule"]
    with tempfile.TemporaryDirectory() as tmp:
        view = Path(tmp)
        for b in range(1,11):
            name = f"bank-{b:02d}"
            folder = archive/"evaluation"/name/"games"
            fixtures = entries[(b-1)*70:b*70]
            assert read(folder/"complete.json")==dict(games=70,schedule_sha256=sha_json(fixtures),
                                                       checkpoint_sha256=final["checkpoint_sha256"])
            for group in folder.glob("final-*"):
                assert all(sha(group/f)==h for f,h in read(group/"archive-sha256.json").items())
            block = view/f"block-{b:02d}"
            block.mkdir()
            (block/"sp1024").symlink_to(folder)
        audited = audit(entries, arms={"sp1024":("",final["checkpoint_step"],final["checkpoint_sha256"])},
                        run=view, check_groups=False)
    later = {(s,i):r for (_,s,i),r in audited.items()}
    ref = workspace/"analysis/results/checkpoint-bank/matches.csv"
    assert sha(ref)==BANK_MATCHES_SHA
    earlier = {}
    with ref.open() as f:
        for row in csv.DictReader(f):
            if row["arm"]!="selfplay512":
                continue
            for k in ("seed","level","policy_slot","stocks_taken","stocks_lost"):
                row[k]=int(row[k])
            for k in ("match_points","damage_taken","damage_dealt"):
                row[k]=float(row[k])
            key = (row["setup_id"],row["policy_slot"])
            assert key not in earlier and (later[key]["seed"],later[key]["level"])==(row["seed"],row["level"])
            earlier[key] = row
    assert len(earlier)==len(later)==700
    out = {}
    for level in [None]+sorted({r["level"] for r in later.values()}):
        a = {key:r for key,r in later.items() if level is None or r["level"]==level}
        b = {key:earlier[key] for key in a}
        out[str(level) if level is not None else "all"] = dict(
            sp512=summarize(list(b.values())),sp1024=summarize(list(a.values())),change=intervals(a,b))
    return out


def sha_json(rows):
    return hashlib.sha256((json.dumps(rows,indent=2)+"\n").encode()).hexdigest()


def duels(workspace, archive, plan, final):
    sys.path[:0] = [str(workspace/"experiments/selfplay-transfer-20261204"),str(workspace)]
    from report import audit_series
    import torch
    weights = torch.load(archive/"update-128/policy.pt",map_location="cpu",weights_only=True,mmap=True)
    rows = {}
    for name in ("duel","anchor-sp512","anchor-sp1024"):
        direct = name=="duel"
        child = plan["parent"] if name=="anchor-sp512" else final["checkpoint_sha256"]
        rows[name] = audit_series(archive/"evaluation"/name/"games",plan["duel" if direct else "anchor"],
                                   child,weights,opponent=plan["parent" if direct else "ppo"])
        assert len(rows[name])==100
    result = {name:summarize(list(games.values())) for name,games in rows.items()}
    result["sp1024_against_sp512"] = intervals(rows["duel"])
    result["change_against_ppo4096"] = intervals(rows["anchor-sp1024"],rows["anchor-sp512"])
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("workspace",type=Path)
    parser.add_argument("archive",type=Path)
    parser.add_argument("phase",choices=["all","bank","duels"],default="all",nargs="?")
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions for the recording audit")
    plan=read(HERE/"schedule.json")
    final=read(args.archive/"update-128/complete.json")
    assert final["round"]==640 and sha(args.archive/"update-128/policy.pt")==final["checkpoint_sha256"]
    history=read(args.archive/"training-audit.json")
    assert len(history)==64 and history[-1]["learner"]==final["checkpoint_sha256"]
    if args.phase=="all":
        for phase in ("bank","duels"):
            subprocess.run([sys.executable,__file__,str(args.workspace),str(args.archive),phase],check=True)
    else:
        report={"bank":bank,"duels":duels}[args.phase](args.workspace,args.archive,plan,final)
        output=args.archive/f"{args.phase}-review.json"
        tmp=output.with_suffix(".tmp")
        tmp.write_text(json.dumps(report,indent=2)+"\n")
        tmp.replace(output)
        print(output)
