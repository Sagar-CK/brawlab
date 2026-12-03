"""Run on the France Boat VM inside the existing offline game namespace."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import multiprocessing
from pathlib import Path
import runpy
import sys
import time
from types import SimpleNamespace


settings_file = Path(__file__).with_name("study.json")
settings = json.loads(settings_file.read_text()) if settings_file.exists() else {}
STUDY = Path.home() / "brawl-boat" / settings.get("study", "history-32-20261124")
WIDTH = STUDY.parent / "eval-50-20261119"
NAME = settings.get("arm", "w256-h32-s101-4h")
FIXTURES_SHA = "a765c7b504cd6588cf88148132bb1e69efbed073fcec3c97b80aa847502324ad"
WIDTH_CONTROLLER_SHA = "670adfcf383af859e12ade9a7a12e2dd75557e346d735392cdebc85ee5792000"


def evaluate(smoke):
    controller = WIDTH / "run-sandbox-evaluation.py"
    if hashlib.sha256(controller.read_bytes()).hexdigest() != WIDTH_CONTROLLER_SHA:
        raise ValueError("width evaluator changed")
    width = runpy.run_path(str(controller))
    runner, spec, bank = width["load_inputs"]()
    if settings.get("input_ablation"):
        runtime = STUDY / "runtime"
        if runner.sha(runtime / "brawl_lab/state_v6.py") != settings["policy_source_sha256"]:
            raise ValueError("the evaluator input mask differs from the staged policy source")
        runner.REPO = runtime
        sys.path.insert(0, str(runtime))
    runner.OUT = STUDY
    fixtures = STUDY / "schedule.json"
    if runner.sha(fixtures) != FIXTURES_SHA:
        raise ValueError("history schedule changed")
    entries = runner.read(fixtures)
    expected = [e for e in bank if int(e["setup_id"].rsplit("-", 1)[1]) < 5]
    if entries != expected or Counter((e["opponent_level"], e["policy_slot"]) for e in entries) != {
        (level, slot): 5 for level in width["LEVELS"] for slot in (0, 1)
    }:
        raise ValueError("missing or changed matched fixtures")
    if smoke:
        # Play the existing policy on four other paired setups, outside the 70-game screen.
        screen_ids = {e["setup_id"] for e in entries}
        other = [e["setup_id"] for e in bank if e["setup_id"] not in screen_ids]
        groups = [list(dict.fromkeys(other))[:4]]
        arm = "w256-s101-4h"
        label = "readiness"
    else:
        endpoint = runner.read(STUDY / "complete.json")
        checkpoint = STUDY / endpoint["checkpoint"]
        if (endpoint["endpoint_seconds"] != settings.get("endpoint_seconds", 14400) or checkpoint.parent != STUDY
                or checkpoint.name != f"policy-step-{endpoint['step']:07d}.pt"
                or runner.sha(checkpoint) != endpoint["sha256"]):
            raise ValueError("expected the sealed study checkpoint")
        import torch
        weights = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
        cfg = weights["config"]
        if (cfg["history"], cfg["width"], weights["args"]["seed"], weights["step"]) != (32, 256, 101, endpoint["step"]):
            raise ValueError("unexpected history, width, training seed or checkpoint step")
        if cfg["variant"] != settings.get("variant", "pooled"):
            raise ValueError("unexpected checkpoint encoder")
        if cfg.get("input_ablation", "none") != settings.get("input_ablation", "none"):
            raise ValueError("checkpoint has the wrong input ablation")
        del weights
        spec["arms"].append(dict(name=NAME, width=256, step=endpoint["step"],
                                 checkpoint=str(checkpoint), sha256=endpoint["sha256"]))
        spec["schedules"]["remaining"] = {"path": str(fixtures), "sha256": FIXTURES_SHA}
        ids = list(dict.fromkeys(e["setup_id"] for e in entries))
        groups = [ids[i:i + 4] for i in range(0, 28, 4)] + [ids[28:]]
        arm, label = NAME, settings.get("variant", "history")
    accepted = 0
    status = STUDY / ("readiness.json" if smoke else "status.json")
    total = sum(2 * len(group) for group in groups)
    for i, group in enumerate(groups):
        prefix = f"adaptive-{label}-{i:02d}-"
        attempts = sorted((STUDY / "diagnostics").glob(prefix + "*"))
        finished = [p / "result.json" for p in attempts if (p / "result.json").exists()]
        if len(finished) > 1:
            raise ValueError(f"multiple completed attempts for {group}")
        if not finished:
            trial = prefix + f"{len(attempts) + 1:03d}"
            runner.write(status, dict(state="running", accepted=accepted, total=total, trial=trial))
            args = SimpleNamespace(arm=arm, setups=",".join(group), reverse=bool(i % 2), trial=trial)
            try:
                # The shared CPU policy initializes PyTorch's process-wide thread pool once per batch.
                process = multiprocessing.get_context("fork").Process(target=width["run_batch"],
                                                                      args=(args, runner, spec))
                process.start()
                process.join()
                if process.exitcode:
                    raise RuntimeError(f"{trial} exited {process.exitcode}, see controller log")
            except Exception as error:
                runner.write(status, dict(state="paused", accepted=accepted, total=total,
                                          trial=trial, error=str(error)))
                raise
            finished = [STUDY / "diagnostics" / trial / "result.json"]
        accepted += width["verify_result"](finished[0], arm, group)
    if accepted != total:
        raise ValueError(f"incomplete {label} screen")
    runner.write(status, dict(state="complete", accepted=accepted, total=total, finished=time.time()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    with (STUDY / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if settings.get("input_ablation"):
            with (STUDY.parent / "entity-inputs-32.lock").open("a") as arenas:
                fcntl.flock(arenas, fcntl.LOCK_EX)
                evaluate(args.smoke)
        else:
            evaluate(args.smoke)
