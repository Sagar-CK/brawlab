"""Re-score the final frozen checkpoint and its archived, fixture-matched baselines."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]/"runs"/HERE.name
PRIOR = ROOT.parent/"selfplay-transfer-20261204"
sys.path.insert(0,str(HERE.parent/PRIOR.name))
import report as transfer
import report_development as dev

def main():
    assert __debug__ and transfer.sha(HERE/"schedule.json")=="765f11c225f15c3132d94e1c1a4ddd8ecb5d08f44519dcecb02574c0ccfe7ec6"
    read=transfer.read
    plan=read(HERE/"schedule.json")
    history=read(ROOT/"audited-rounds.json")
    assert len(history)==32 and history[-1]["round"]==64
    child=history[-1]["update"]["checkpoint_sha256"]
    parent=plan["parent"]
    final=ROOT/"update-64/policy.pt"
    assert transfer.sha(final)==child
    weights=torch.load(final,map_location="cpu",mmap=True,weights_only=True)
    suites=plan["suites"]
    evaluation=ROOT/"evaluation"
    seen={"duel":transfer.audit_series(evaluation/"duel/games",suites["duel"],child,weights,opponent=parent)}
    for test in ("dummy","chosen"):
        for arm,folder,digest in (("sp256",PRIOR/(test+"-selfplay")/"games",parent),
                                  ("sp512",evaluation/test/"games",child)):
            seen[test+"-"+arm]=transfer.audit_series(folder,suites[test],digest,weights)
        # Byte-for-byte equality of the game settings and lane assignments.
        def lanes(folder):
            out={}
            for f in folder.glob("final-*/diagnostics/rolling/*/accepted.json"):
                r=read(f)["row"]
                out[(r["setup_id"],r["policy_slot"])]=(f.parent.name,transfer.sha(f.parent/"autoplay.json"),transfer.sha(f.parent/"warp.json"))
            return out
        assert lanes(PRIOR/(test+"-selfplay")/"games")==lanes(evaluation/test/"games")
    rows={dev.identity(r):r for r in suites["development"]}
    assert len(rows)==70 and hashlib.sha256((json.dumps(suites["development"],indent=2)+"\n").encode()).hexdigest()==dev.SCHEDULE
    old,lanes=dev.recordings(PRIOR/"development-selfplay/games",rows,parent,weights)
    new,_=dev.recordings(evaluation/"development/games",rows,child,weights,lanes)
    levels=sorted({r["level"] for r in new.values()})
    overall=transfer.compare(seen,parent_arm="sp256",child_arm="sp512")
    summary=dict(parent=parent,child=child,transfer={k:transfer.arm_summary(v) for k,v in seen.items()},
                 paired_transfer=overall,development={a:transfer.arm_summary(rs) for a,rs in (("sp256",old),("sp512",new))},
                 paired_development=dev.compare(new,old),per_level={})
    for level in levels:
        subset={k:r for k,r in new.items() if r["level"]==level}
        summary["per_level"][level]=dict(sp512=transfer.arm_summary(subset),
            sp256=transfer.arm_summary({k:old[k] for k in subset}), change=dev.compare(subset,old))
    summary_file=ROOT/"endpoint-review.json"
    summary_file.write_text(json.dumps(summary,indent=2)+"\n")
    with (ROOT/"endpoint-matches.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,["suite","setup_id","policy_slot","outcome","match_points","damage_dealt","damage_taken","stocks_taken","stocks_lost","seconds"],extrasaction="ignore")
        writer.writeheader()
        for name, records in {**seen,"development-sp256":old,"development-sp512":new}.items():
            for (setup,slot),r in sorted(records.items()):
                writer.writerow({**r,"suite":name,"setup_id":setup,"policy_slot":slot})
    print(summary_file)

if __name__=="__main__":
    main()
