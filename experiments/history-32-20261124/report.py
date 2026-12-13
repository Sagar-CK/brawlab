"""Verify the accepted Boat recordings and summarize matched development games."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
POOLED = "w256-h32-s101-4h"
BOT = "chosen-reference"
LEVELS = (1, 3, 4, 5, 6, 7, 8)


def read(path):
    return json.loads(path.read_bytes())


def key(row):
    return row["setup_id"], int(row["policy_slot"])


def paired_scores(schedule, candidate, control):
    # Resample five setups per level, keeping both slots and both policies together.
    rng = np.random.default_rng(101)
    bootstrap = np.zeros(50000)
    for level in LEVELS:
        setups = sorted({e["setup_id"] for e in schedule if e["opponent_level"] == level})
        diff = [sum(candidate[s, i] - control[s, i] for i in (0, 1)) for s in setups]
        bootstrap += rng.choice(diff, size=(len(bootstrap), 5)).sum(axis=1)
    deltas = [candidate[k] - control[k] for k in candidate]
    return dict(score_difference=sum(deltas) / 70,
                paired_95pct_interval=np.quantile(bootstrap / 70, [.025, .975]).tolist(),
                higher=sum(d > 0 for d in deltas), equal=deltas.count(0), lower=sum(d < 0 for d in deltas))


def report(study="history"):
    run = ROOT / f"runs/{study}-32-20261124"
    out = ROOT / f"docs/figures/{study}-20261124"
    if study == "entity":
        candidate = read(ROOT / "experiments/entity-32-20261124/study.json")["arm"]
        control, source_study = POOLED, "history-20261124"
    else:
        candidate, control, source_study = POOLED, "w256-s101-4h", "width-20261120"
    status = read(run / "status.json")
    assert (status["state"], status["accepted"], status["total"]) == ("complete", 70, 70)
    endpoint = read(run / "complete.json")
    schedule = read(Path(__file__).with_name("schedule.json"))
    assert read(run / "schedule.json") == schedule
    fixtures = {key(e): e for e in schedule}
    assert len(fixtures) == len(schedule) == 70
    assert Counter((e["opponent_level"], e["policy_slot"]) for e in schedule) == {
        (level, slot): 5 for level in LEVELS for slot in (0, 1)}
    for line in (run / "raw-sha256.txt").read_text().splitlines():
        expected, name = line.split("  ", 1)
        with (run / name).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == expected, name
    with (ROOT / "docs/figures" / source_study / "matches.csv").open() as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames
        rows = [r for r in reader if key(r) in fixtures and r["arm"] in (control, BOT)]
    if study == "history":
        with (run / "controls.csv").open() as source:
            assert list(csv.DictReader(source)) == rows
    samples = 0
    for path in sorted((run / "diagnostics").glob(f"adaptive-{study}-*/result.json")):
        result = read(path)
        assert result["arm"] == candidate and result["instances"] == 8
        checks = {}
        for p in path.parent.glob("*/input-parity.json"):
            for check in read(p):
                assert check["file"] not in checks and check["samples"] > 0
                assert not check["errors"] and not check["training_conversion_differences"]
                assert check["offset_checks"]["mismatches"] == 0
                assert max(check["max_abs_by_feature"].values()) == 0
                checks[check["file"]] = p.parent / "matches" / check["file"]
                samples += check["samples"]
        for r in result["matches"]:
            assert r["complete"] and r["benchmark_valid"] and not r["setup_checks"] and r["applied_match"] == 1
            header = checks.pop(r["file"])
            fixture = fixtures[key(r)]
            assert read(header)["config"]["entry"] == fixture and r["level"] == fixture["opponent_level"]
            assert header.with_suffix(".bin.z").is_file()
            with np.load(header.with_suffix(".policy.npz"), allow_pickle=False) as data:
                meta = json.loads(str(data["meta"]))
            assert Path(meta["checkpoint"]).name == endpoint["checkpoint"] and meta["step"] == endpoint["step"]
            assert meta["sampling_seed"] == fixture["policy_rng_seed"] and meta["mode"] == "sample"
            assert meta["input_precision"] == "collector3-f32-v1"
            rows.append(dict(arm=candidate, setup_id=r["setup_id"], policy_slot=r["policy_slot"], level=r["level"],
                             outcome=r["outcome"], match_points=r["match_points"], median_decision_ms=r["policy_ms_median"]))
        assert not checks
    scores = {}
    summary = {}
    for arm in (candidate, control, BOT):
        arm_rows = [r for r in rows if r["arm"] == arm]
        assert len(arm_rows) == 70 and {key(r) for r in arm_rows} == fixtures.keys()
        assert all(float(r["match_points"]) == {"win": 1, "draw": .5, "loss": 0}[r["outcome"]] for r in arm_rows)
        scores[arm] = {key(r): float(r["match_points"]) for r in arm_rows}
        summary[arm] = dict(Counter(r["outcome"] for r in arm_rows))
    review = dict(outcomes=summary, sampled_decisions_checked=samples,
                  **paired_scores(schedule, scores[candidate], scores[control]))
    if study == "entity":
        review["paired_vs_chosen"] = paired_scores(schedule, scores[candidate], scores[BOT])
        review["training"] = {}
        for arm, folder in [(candidate, run), (control, ROOT / "runs/history-32-20261124")]:
            receipt = read(folder / "complete.json")
            assert receipt["endpoint_seconds"] == 14400
            review["training"][arm] = {k: receipt[k] for k in ("step", "targets_seen", "checkpoint", "sha256")}
        review["median_decision_ms"] = {
            arm: float(np.median([float(r["median_decision_ms"]) for r in rows if r["arm"] == arm]))
            for arm in (candidate, control)}
    out.mkdir(parents=True, exist_ok=True)
    with (out / "matches.csv").open("w", newline="") as dest:
        w = csv.DictWriter(dest, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["arm"], key(r))))
    (out / "review.json").write_text(json.dumps(review, indent=2) + "\n")
    print(json.dumps(review))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=("history", "entity"), default="history")
    report(parser.parse_args().study)
