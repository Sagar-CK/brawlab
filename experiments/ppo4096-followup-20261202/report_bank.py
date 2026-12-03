"""Audit the reopened bank. Use --publish to export its per-game scores and review."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUN = REPO / "runs/ppo4096-bank-followup-20261202"
sys.path.insert(0,str(HERE.parent/"final-test-20261130"))
from evaluate import schedule
from report import audit, compare, LEVELS, NAMES


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def main():
    if not __debug__:
        raise RuntimeError("The recording audit requires enabled assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    plan = json.loads((HERE/"evaluation.json").read_bytes())
    for n in range(1,11):
        path = RUN/"archives"/f"block-{n:02d}.tar"
        assert digest(path)==path.with_suffix(".sha256").read_text().strip()
    cp = plan["checkpoint"]
    fixtures = schedule(REPO/plan["bank"])
    records = audit(fixtures,arms={"ppo4096":("",cp["checkpoint_step"],cp["checkpoint_sha256"])},
                    run=RUN,check_groups=False)
    source = REPO / plan["existing_comparison"]
    assert digest(source)==plan["existing_comparison_sha256"]
    with source.open() as f:
        for row in csv.DictReader(f):
            for k in ("policy_slot","level","seed","stocks_taken","stocks_lost"):
                row[k]=int(row[k])
            for k in ("match_points","net_damage","damage_dealt","damage_taken","seconds","stock_margin"):
                row[k]=float(row[k])
            key=(row["arm"],row["setup_id"],row["policy_slot"])
            assert key not in records
            records[key]=row
    assert len(records)==2100
    for entry in fixtures:
        for arm in ("imitation","ppo2048","ppo4096"):
            row=records[arm,entry["setup_id"],entry["policy_slot"]]
            assert (row["seed"],row["level"])==(entry["seed"],entry["opponent_level"])
    report={}
    for name, levels in [("All",LEVELS),*((NAMES[l],(l,)) for l in LEVELS)]:
        summary={}
        for arm in ("imitation","ppo2048","ppo4096"):
            rows=[r for r in records.values() if r["arm"]==arm and r["level"] in levels]
            summary[arm]=dict(games=len(rows),points=sum(r["match_points"] for r in rows),
                              outcomes={k:sum(r["outcome"]==k for r in rows) for k in ("win","draw","loss")},
                              means={k:sum(r[k] for r in rows)/len(rows) for k in ("damage_dealt","damage_taken","net_damage","stock_margin")})
        for arm in ("imitation","ppo2048"):
            summary["difference_vs_"+arm]=compare(records,levels,endpoint="ppo4096",reference=arm)
        report[name]=summary
    review = json.dumps(report, indent=2) + "\n"
    (RUN / "audited-review.json").write_text(review)
    if args.publish:
        out = REPO / "docs/figures/reopened-bank"
        out.mkdir(parents=True, exist_ok=True)
        fields = ("setup_id", "policy_slot", "seed", "level", "outcome", "match_points",
                  "stocks_taken", "stocks_lost", "damage_dealt", "damage_taken", "seconds")
        with (out / "ppo4096-matches.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            for fixture in fixtures:
                writer.writerow(records["ppo4096", fixture["setup_id"], fixture["policy_slot"]])
        (out / "review.json").write_text(review)
    print(json.dumps(report["All"],indent=2))


if __name__=="__main__":
    main()
