"""Audit both final policies against the reserved bank and compare matched setups."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from brawl_lab.state_arena import score
from evaluate import ARMS, LEVELS, key, schedule

REPO = Path(__file__).resolve().parents[2]
RUN = REPO / "runs/final-test-20261130"
NAMES = dict(zip(LEVELS, ("Dummy", "Weak", "Easy", "Medium", "Hard", "Extreme", "Chosen")))


def read(path):
    return json.loads(path.read_bytes())


def audit(entries, *, arms=None, run=RUN, check_groups=True):
    arms = ARMS if arms is None else arms
    records = {}
    for block in range(1, 11):
        scheduled = entries[(block-1)*70:block*70]
        for arm, (_, step, checkpoint) in arms.items():
            for group in range(1, 10):
                batch = Path(f"block-{block:02d}", arm, f"final-{group:02d}")
                if check_groups:
                    archive = run / "archives" / ("_".join(batch.parts) + ".tar")
                    with archive.open("rb") as stream:
                        assert hashlib.file_digest(stream, "sha256").hexdigest() == read(archive.with_suffix(".json"))["sha256"]
                frozen = scheduled[(group-1)*8:group*8]
                directory = run / batch
                assert read(directory/"schedule.json") == frozen
                trial = directory/"diagnostics/rolling"
                rows = read(trial/"result.json")["matches"]
                assert len(rows) == len(frozen)
                for i, (entry, row) in enumerate(zip(frozen, rows, strict=True), 1):
                    area = trial/f"BrawlhallaAirBoat{i}"
                    sealed = read(area/"accepted.json")
                    assert sealed["checkpoint"] == checkpoint and sealed["row"] == row
                    header = area/"matches"/row["file"]
                    assert read(header)["config"]["entry"] == entry and key(row) == key(entry)
                    computed = score(header)
                    for k in ("outcome","match_points","stocks_taken","stocks_lost","damage_dealt","damage_taken","seconds","policy_decisions","applied_match","setup_checks","benchmark_valid","complete"):
                        assert row[k] == computed[k], (header,k)
                    assert row["complete"] and row["benchmark_valid"] and row["applied_match"] == 1
                    [check] = read(area/"input-parity.json")
                    assert check["file"] == row["file"] and check["slot"] == entry["policy_slot"]
                    assert check["samples"] > 0 and not check["errors"] and not check["training_conversion_differences"]
                    assert not check["offset_checks"]["mismatches"] and max(check["max_abs_by_feature"].values()) == 0
                    with np.load(header.with_suffix(".policy.npz")) as side:
                        meta = json.loads(str(side["meta"]))
                        assert meta["behavior_sha256"] == checkpoint and meta["step"] == step
                        assert meta["sampling_seed"] == entry["policy_rng_seed"] and meta["mode"] == "sample"
                        assert meta["window"] == 32 and meta["input_precision"] == check["input_precision"] == "collector3-f32-v1"
                    ident = (arm, *key(entry))
                    assert ident not in records
                    cols = ("setup_id","policy_slot","level","seed","outcome","match_points","stocks_taken","stocks_lost",
                            "damage_dealt","damage_taken","seconds","policy_ms_median")
                    records[ident] = dict(arm=arm, **{k:row[k] for k in cols}, net_damage=row["damage_dealt"]-row["damage_taken"],
                                          stock_margin=row["stocks_taken"]-row["stocks_lost"])
    assert len(records) == len(arms) * len(entries)
    return records


def compare(records, levels, *, endpoint="ppo2048", reference="imitation"):
    rng = np.random.default_rng(101)
    keys = ("match_points", "net_damage", "stock_margin")
    samples = np.zeros((50000,len(keys)))
    observed = np.zeros(len(keys))
    n = 0
    for level in levels:
        setups = sorted({r["setup_id"] for r in records.values() if r["level"] == level})
        assert len(setups) == 50
        diffs = np.array([[sum(records[endpoint,s,slot][k]-records[reference,s,slot][k]
                               for slot in (0,1)) for k in keys] for s in setups])
        observed += diffs.sum(axis=0)
        n += 2*len(setups)
        samples += diffs[rng.integers(len(setups), size=(len(samples),len(setups)))].sum(axis=1)
    ci = np.quantile(samples,[.025,.975],axis=0)
    out = {}
    for i,k in enumerate(keys):
        scale = 1 if k == "match_points" else n
        out[k] = dict(difference=observed[i]/scale,low=ci[0,i]/scale,high=ci[1,i]/scale)
    return out


def main():
    entries = schedule(REPO/"experiments/size-pilot-20261115/final-bank.json")
    records = audit(entries)
    with (RUN/"matches.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(next(iter(records.values()))),lineterminator="\n")
        w.writeheader()
        w.writerows(records[k] for k in sorted(records))
    summaries = {}
    for name,levels in [("All",LEVELS),("Hard through Chosen",(6,7,8)),*((NAMES[l],(l,)) for l in LEVELS)]:
        summary = {}
        for arm in ARMS:
            rs=[r for r in records.values() if r["arm"]==arm and r["level"] in levels]
            summary[arm] = dict(games=len(rs),points=sum(r["match_points"] for r in rs),
                outcomes={k:sum(r["outcome"]==k for r in rs) for k in ("win","draw","loss")},
                stocks_taken=sum(r["stocks_taken"] for r in rs),stocks_lost=sum(r["stocks_lost"] for r in rs),
                **{k:sum(r[k] for r in rs)/len(rs) for k in ("damage_dealt","damage_taken","net_damage","stock_margin")})
        summaries[name] = dict(**summary,paired=compare(records, levels))
    (RUN/"review.json").write_text(json.dumps(dict(checkpoints={k:v[2] for k,v in ARMS.items()},
        method="50,000 bootstrap samples of setups within difficulty, keeping both fighter slots and both policies paired",
        summaries=summaries),indent=2)+"\n")
    print(json.dumps(summaries["All"],indent=2))


if __name__ == "__main__":
    main()
