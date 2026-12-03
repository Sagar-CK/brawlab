"""Run one training batch or one part of the final development suite on Boat."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
PILOT = json.loads((ROOT / "study.json").read_bytes())


def batch(phase, n):
    if phase == "train":
        settings = PILOT if n <= 4 else json.loads((ROOT / ("through-4096.json" if n > 256 else "through-2048.json" if n > 128 else "through-1024.json" if n > 32 else "extension.json")).read_bytes())
        if n not in range(1, len(settings["train_rounds"]) + 1):
            raise ValueError(n)
        entries, prior = settings["train_rounds"][n-1], n-1
    else:
        prior = {"eval": 4, "eval128": 16, "eval256": 32, "eval512": 64, "eval1024": 128, "eval2048": 256}[phase]
        entries = PILOT["evaluation"][8*(n-1):8*n]
        if n not in range(1, 10) or len(entries) not in (6, 8):
            raise ValueError(n)
    work = ROOT / f"{phase}-{n:02d}"
    work.mkdir(exist_ok=True)
    if prior:
        release = json.loads((ROOT / f"round-{prior:02d}/complete.json").read_bytes())
        cp = ROOT / f"round-{prior:02d}/policy.pt"
        step, sha = release["checkpoint_step"], release["checkpoint_sha256"]
    else:
        cp, step, sha = ROOT / "parent.pt", PILOT["parent_step"], PILOT["parent_sha256"]
    schedule = work / "schedule.json"
    data = (json.dumps(entries, indent=2) + "\n").encode()
    if schedule.exists() and schedule.read_bytes() != data:
        raise ValueError("existing batch schedule changed")
    schedule.write_bytes(data)
    (work / "game-wait-trials.json").write_text('{"widths":[256]}\n')
    lib = runpy.run_path(str(ROOT / "collect.py"))
    tick_switch = ROOT / "tick-inputs-enabled.json"
    if tick_switch.exists() and (phase in ("eval1024", "eval2048") or
                                 (phase == "train" and n >= json.loads(tick_switch.read_bytes())["first_round"])):
        setting = json.loads(tick_switch.read_bytes())
        engine = ROOT / "tick-inputs-v1"
        for name in ("libtick_inputs.so", "tick_inputs.py"):
            if hashlib.sha256((engine / name).read_bytes()).hexdigest() != setting["sha256"][name]:
                raise ValueError(f"unexpected tick packer {name}")
        sys.path.insert(0, str(BASE / "same-day-evaluator"))
        from brawl_lab import state_play_cpu
        runpy.run_path(str(engine / "tick_inputs.py"))["install"](state_play_cpu, engine / "libtick_inputs.so")
        (work / "tick-inputs.json").write_text(json.dumps(setting) + "\n")
    switch = ROOT / "active-entities-enabled.json"
    if phase == "train" and switch.exists() and n >= json.loads(switch.read_bytes())["first_round"]:
        sys.path.insert(0, str(BASE / "same-day-evaluator"))
        from brawl_lab import state_play_cpu
        from active_entities import install
        install(state_play_cpu)
        (work / "inference-backend.json").write_text(json.dumps({
            "backend": "active-entities", "checkpoint_sha256": sha,
        }) + "\n")
    prefix = "adaptive-ppo-"
    trial = prefix + f"{len(list((work/'diagnostics').glob(prefix+'*')))+1:03d}"
    options = {}
    if phase in ("eval1024", "eval2048"):
        queue_config = ROOT / ("rolling-eval2048-enabled.json" if phase == "eval2048" else "rolling-eval-enabled.json")
        if queue_config.exists():
            queue_source = ROOT / ("rolling_eval_2048.py" if phase == "eval2048" else "rolling_eval.py")
            if hashlib.sha256(queue_source.read_bytes()).hexdigest() != json.loads(
                queue_config.read_bytes()
            )["evaluator_source_sha256"]:
                raise ValueError("rolling evaluator source differs from the verified version")
            options["rolling_benchmark"] = runpy.run_path(str(queue_source))["benchmark"]
        elif phase == "eval2048" or any(ROOT.glob(f"{phase}-*/diagnostics/adaptive-ppo-rolling")):
            raise ValueError("resume the existing rolling evaluation before using a different queue")
    lib["collect"](trial, folder=work, parent_sha=sha, checkpoint=cp, step=step, instances=len(entries),
                   label=f"ppo-{phase}-{prior}", schedule_sha=hashlib.sha256(data).hexdigest(),
                   source=BASE / "success-weighted-20261126/resume-20261125/run-shared.py",
                   runner_sha="b0b1021c88aaf4dd873e1e19df48e1c8c72edd71f095fdcab548a4eaf66c4b40", **options)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["train", "eval", "eval128", "eval256", "eval512", "eval1024", "eval2048"])
    parser.add_argument("number", type=int)
    args = parser.parse_args()
    with (ROOT / "spectator.lock").open("a") as spectator_lock:
        fcntl.flock(spectator_lock, fcntl.LOCK_SH)
        batch(args.phase, args.number)
