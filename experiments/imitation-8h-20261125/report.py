"""Compare three checkpoints from one imitation run on the frozen development suite."""

import csv
import hashlib
import json
import runpy
from collections import Counter
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "docs/figures/imitation-20261125"
RUNS = ROOT / "runs"
PARENT = RUNS / "entity-32-20261124"
CONTINUATION = RUNS / HERE.name
shared = runpy.run_path(str(HERE.parent / "inputs-32-20261125/report.py"))
read = shared["read"]
key = shared["key"]
LEVELS = shared["LEVELS"]


def checkpoint(hours, folder, settings, parent, resume):
    receipt = read(folder / "complete.json")
    assert receipt["endpoint_seconds"] == hours * 3600
    if hours == 4:
        assert receipt["sha256"] == settings["parent_policy_sha256"] == resume["parent_policy_sha256"]
        assert (receipt["step"], receipt["targets_seen"]) == (resume["parent_step"], resume["parent_targets"])
        assert parent["args"]["seed"] == 101
    else:
        proof = read(folder / "verified-checkpoint.json")
        assert receipt == read(CONTINUATION / f"modal-release-{hours}h.json")
        assert receipt["call_id"] == settings["call_id"] == read(folder / "study.json")["call_id"]
        assert receipt["parent_policy_sha256"] == settings["parent_policy_sha256"]
        assert all(receipt[k] == proof[k] for k in ("checkpoint", "sha256", "step", "targets_seen"))
        assert proof["model"] == parent["model"] and proof["seed"] == parent["args"]["seed"]
        assert proof["resume"] and proof["input_ablation"] == settings["input_ablation"] == "none"
        assert proof["policy_source_sha256"] == settings["policy_source_sha256"]
        assert proof["format"] == "v6" and proof["input_precision"] == "collector3-f32-v1"
        assert parent["data"]["implementation_sha256"] == resume["parent_source_sha256"]
        assert proof["data"]["implementation_sha256"] == resume["continuation_source_sha256"]
        assert all(proof["data"][k] == v for k, v in parent["data"].items() if k != "implementation_sha256")
    return {k: receipt[k] for k in ("checkpoint", "sha256", "step", "targets_seen")}


def main():
    study = read(HERE / "study.json")
    config = read(PARENT / "config.json")
    resume = read(CONTINUATION / "resume.json")
    model = config["model"]
    assert (model["variant"], model["width"], model["history"], model.get("input_ablation", "none")) == (
        "entity", 256, 32, "none"
    )
    assert read(CONTINUATION / "call.json")["call_id"] == study["call_id"]
    assert read(CONTINUATION / "modal-complete.json") == read(CONTINUATION / "modal-release-8h.json")
    schedule_path = HERE.parent / "history-32-20261124/schedule.json"
    schedule_sha256 = hashlib.sha256(schedule_path.read_bytes()).hexdigest()
    assert schedule_sha256 == "a765c7b504cd6588cf88148132bb1e69efbed073fcec3c97b80aa847502324ad"
    schedule = read(schedule_path)
    fixtures = {key(r): r for r in schedule}
    assert len(fixtures) == len(schedule) == 70
    assert Counter((r["opponent_level"], r["policy_slot"]) for r in schedule) == {
        (level, slot): 5 for level in LEVELS for slot in (0, 1)
    }
    with (ROOT / "docs/figures/entity-20261124/matches.csv").open() as f:
        published = {key(r): r for r in csv.DictReader(f) if r["arm"] == shared["FULL"]}
    assert published.keys() == fixtures.keys()
    scores, results, point_maps = [], {}, {}
    versions = set()
    for hours in (4, 6, 8):
        folder = PARENT if hours == 4 else RUNS / f"imitation-{hours}h-20261125"
        arm = f"{study['arm']}-{hours}h"
        training = checkpoint(hours, folder, study, config, resume)
        handoff = read(folder / "handoff.json")
        assert (handoff["state"], handoff["accepted"], handoff["total"]) == ("complete", 70, 70)
        if hours != 4:
            assert read(folder / "study.json")["arm"] == arm
        rows, _, checks = shared["audit_run"](
            folder, arm, fixtures, False, endpoint_seconds=3600 * hours, include_stocks=True
        )
        headers = [p for b in folder.glob("diagnostics/adaptive-entity-*/result.json")
                   for p in b.parent.glob("*/matches/*.json")]
        assert len(headers) == len(rows)
        versions.update(read(p)["version"] for p in headers)
        if hours == 4:
            assert all((r["outcome"], r["match_points"]) ==
                       (published[key(r)]["outcome"], float(published[key(r)]["match_points"])) for r in rows)
        scores.extend(dict(hours=hours, **r) for r in rows)
        point_maps[hours] = {key(r): r["match_points"] for r in rows}
        by_level = {}
        for level in LEVELS:
            matches = [r for r in rows if r["level"] == level]
            by_level[level] = dict(points=sum(r["match_points"] for r in matches),
                                   stock_margin=sum(r["stock_margin"] for r in matches))
        results[hours] = dict(training=training, audit=checks, outcomes=dict(Counter(r["outcome"] for r in rows)),
                              points=sum(point_maps[hours].values()), by_level=by_level,
                              median_decision_ms=median(r["median_decision_ms"] for r in rows))
    assert len(versions) == 1
    paired = {f"{a}h_to_{b}h": shared["paired_scores"](schedule, point_maps[b], point_maps[a])
              for a, b in ((4, 6), (6, 8), (4, 8))}
    review = dict(results=results, paired=paired, paired_units="fraction of 70 available match points",
                  arena_version=versions.pop(), schedule_sha256=schedule_sha256,
                  policy=dict(model=model, seed=config["args"]["seed"], input_ablation="none"),
                  decision_time_note="The 4h checkpoint played on the original France VM. Both later checkpoints played on its replacement.",
                  parent_sha256=study["parent_policy_sha256"], modal_call=study["call_id"])
    OUT.mkdir(parents=True, exist_ok=True)
    shared["write_csv"](OUT / "matches.csv", sorted(scores, key=lambda r: (r["hours"], key(r))))
    (OUT / "review.json").write_text(json.dumps(review, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
