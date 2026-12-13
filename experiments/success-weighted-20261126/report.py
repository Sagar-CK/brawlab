"""Audit the success-weighted and ordinary policies on the same development games."""

import ast
import csv
import hashlib
import json
import runpy
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "docs/figures/success-weighted-20261126"
BASE = ROOT / "runs/entity-32-20261124"
RUN = ROOT / "runs" / HERE.name
shared = runpy.run_path(str(HERE.parent / "inputs-32-20261125/report.py"))
read, key, levels = shared["read"], shared["key"], shared["LEVELS"]


def verify_training():
    baseline = read(BASE / "config.json")
    config = read(RUN / "modal-config.json")
    study = read(HERE / "study.json")
    call = read(RUN / "modal-call.json")
    proof = read(RUN / "verified-checkpoint.json")
    plain, weighted = (read(d / "complete.json") for d in (BASE, RUN))
    assert read(RUN / "study.json") == study
    assert read(RUN / "submission.json")["call_id"] == call["call_id"] == study["call_id"]
    assert call["baseline_sha256"] == plain["sha256"]
    assert weighted == read(RUN / "modal-complete.json")
    for field in ("step", "checkpoint", "targets_seen", "sha256"):
        assert weighted[field] == proof[field]
    assert proof["policy_source_sha256"] == study["policy_source_sha256"]
    assert all(proof[k] == config[k] for k in ("args", "data", "model"))
    assert (proof["format"], proof["input_precision"]) == ("v6", "collector3-f32-v1")
    assert baseline["model"] == config["model"]
    model = config["model"]
    assert (model["variant"], model["width"], model["history"], model.get("input_ablation", "none")) == (
        "entity", 256, 32, "none"
    )
    args = config["args"]
    assert args["seed"] == 101 and args["init"] is None and args["resume"] is False
    assert {k: v for k, v in baseline["args"].items() if k not in ("out", "wandb_group")} == {
        k: v for k, v in args.items() if k not in ("out", "wandb_group")
    }
    assert {k: v for k, v in baseline["data"].items() if k != "implementation_sha256"} == {
        k: v for k, v in config["data"].items() if k != "implementation_sha256"
    }
    for tag, record, source_key in (("plain", baseline, "parent_source_sha256"),
                                     ("weighted", config, "weighted_source_sha256")):
        source = {p.name: p.read_text() for p in (RUN / f"{tag}-source").glob("*.py")}
        digest = hashlib.sha256(json.dumps(source, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        assert digest == record["data"]["implementation_sha256"] == call[source_key]
    assert (RUN / "weighted-source/state_v6.py").read_bytes() == (RUN / "plain-source/state_v6.py").read_bytes()
    def sampling_code(tag):
        tree = ast.parse((RUN / f"{tag}-source/v6_data.py").read_text())
        batches = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Batches")
        methods = {n.name: n for n in batches.body if isinstance(n, ast.FunctionDef)}
        return [ast.dump(methods[name]) for name in ("__init__", "selection", "__getitem__")]
    assert sampling_code("weighted") == sampling_code("plain")
    # Verify cumulative exposure throughout training, as well as at the sealed endpoint.
    def counts(tag):
        data = (RUN / f"{tag}-train.jsonl").read_bytes().splitlines()
        return [(r["step"], r["targets_seen"]) for r in map(json.loads, data)]
    logs = counts("weighted")
    assert logs == counts("plain") and logs
    assert weighted["matched_exposure"] and (plain["step"], plain["targets_seen"]) == (
        weighted["step"], weighted["targets_seen"]
    ) == (54573, 1348193064)
    assert plain["endpoint_seconds"] == weighted["endpoint_seconds"] == 14400
    for flag in ("status", "handoff", "readiness"):
        status = read(RUN / f"{flag}.json")
        count = 8 if flag == "readiness" else 70
        assert (status["state"], status["accepted"], status["total"]) == ("complete", count, count)
    fields = ("step", "targets_seen", "sha256", "saved_seconds")
    return dict(seed=args["seed"], train_matches=config["data"]["train_matches"],
                train_sha256=config["data"]["train_sha256"], matching_log_entries=len(logs),
                modal_call=study["call_id"], plain={k: plain[k] for k in fields},
                weighted={k: weighted[k] for k in fields})


def summarize(rows):
    def totals(selected):
        return dict(games=len(selected), points=sum(r["match_points"] for r in selected),
                    stocks_taken=sum(r["stocks_taken"] for r in selected),
                    stocks_lost=sum(r["stocks_lost"] for r in selected),
                    stock_margin=sum(r["stock_margin"] for r in selected))
    return dict(**totals(rows), outcomes=dict(Counter(r["outcome"] for r in rows)),
                by_level={level: totals([r for r in rows if r["level"] == level]) for level in levels},
                hard_extreme_chosen=totals([r for r in rows if r["level"] >= 6]),
                median_decision_ms=median(r["median_decision_ms"] for r in rows))


def main():
    training = verify_training()
    schedule_path = HERE.parent / "history-32-20261124/schedule.json"
    schedule = read(schedule_path)
    fixtures = {key(r): r for r in schedule}
    schedule_sha = hashlib.sha256(schedule_path.read_bytes()).hexdigest()
    assert schedule_sha == "a765c7b504cd6588cf88148132bb1e69efbed073fcec3c97b80aa847502324ad"
    assert len(fixtures) == len(schedule) == 70
    assert Counter((r["opponent_level"], r["policy_slot"]) for r in schedule) == {
        (level, slot): 5 for level in levels for slot in (0, 1)
    }
    with (ROOT / "docs/figures/imitation-20261125/matches.csv").open() as f:
        published = {key(r): r for r in csv.DictReader(f) if r["hours"] == "4"}
    assert published.keys() == fixtures.keys()
    scores, maps, results, checks, versions = [], {}, {}, {}, set()
    for label, folder, arm in (("plain", BASE, shared["FULL"]), ("weighted", RUN, read(HERE / "study.json")["arm"])):
        rows, _, checks[label] = shared["audit_run"](folder, arm, fixtures, False, include_stocks=True)
        # The two checkpoints share a filename because they reached the same update.
        # Verify the study directory in each game's sidecar as well.
        checkpoint = Path("/home/user/brawl-boat") / folder.name / read(folder / "complete.json")["checkpoint"]
        headers = [h for batch in folder.glob("diagnostics/adaptive-entity-*/result.json")
                   for h in batch.parent.glob("*/matches/*.json")]
        assert len(headers) == len(rows) == 70
        for h in headers:
            versions.add(read(h)["version"])
            with np.load(h.with_suffix(".policy.npz"), allow_pickle=False) as side:
                meta = json.loads(str(side["meta"]))
                assert Path(meta["checkpoint"]) == checkpoint
                assert (meta["window"], meta["temperature"], meta["inputs"], meta["commit"]) == (32, 1.0, "v6", 1)
        if label == "plain":
            for r in rows:
                old = published[key(r)]
                assert r["outcome"] == old["outcome"] and r["match_points"] == float(old["match_points"])
                assert all(r[k] == int(old[k]) for k in ("stocks_taken", "stocks_lost", "stock_margin"))
        scores.extend(dict(objective=label, **r) for r in rows)
        maps[label] = {key(r): r["match_points"] for r in rows}
        results[label] = summarize(rows)
    assert len(versions) == 1
    paired = shared["paired_scores"](schedule, maps["weighted"], maps["plain"])
    review = dict(training=training, arena_version=versions.pop(), schedule_sha256=schedule_sha,
                  decision_time_note="The ordinary policy played on the original France VM and the weighted policy on its replacement.",
                  audit=checks, results=results, paired_match_points=dict(
                      difference=paired["score_difference"] * len(fixtures),
                      interval_95=[v * len(fixtures) for v in paired["paired_95pct_interval"]],
                      higher=paired["higher"], equal=paired["equal"], lower=paired["lower"],
                      method="50,000 bootstrap samples of setups within each difficulty, keeping both fighter slots together."))
    OUT.mkdir(parents=True, exist_ok=True)
    shared["write_csv"](OUT / "matches.csv", sorted(scores, key=lambda r: (r["objective"], key(r))))
    (OUT / "review.json").write_text(json.dumps(review, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
