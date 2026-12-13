"""Play PPO-4,096 (round 512) on the 70 shared development games, on Boat while no other arena job runs."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
PPO = BASE / "ppo-bots-20261128"
COMMON = BASE / "chosen-followup-20261201/common_evaluation.py"
COMMON_SHA = "e4461dde41c7f7a95b1d83babbb4caaacd3b1676cb304eeeab0a09e4812c1a8a"
SELFPLAY = BASE / "ppo4096-followup-20261202/selfplay-status.json"
ARENA = BASE / "linux-study/benchmark.lock"
ARM, ROUND, STEP = "ppo4096", 512, 78104
WEIGHTS = f"round-{ROUND}/policy.pt"
WEIGHTS_SHA = "28dbda1e9ee330798cc7a8ce34b11014996b0bd9ebee821161b5a5973e4da281"
SCHEDULE_SHA = "a765c7b504cd6588cf88148132bb1e69efbed073fcec3c97b80aa847502324ad"


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_inputs():
    """The evaluator that scored the test bank, the 70 development games and the sealed round-512 weights."""
    if sha(COMMON) != COMMON_SHA:
        raise ValueError("The evaluator adapter changed")
    spec = importlib.util.spec_from_file_location("frozen_evaluator", COMMON)
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    entries = read(PPO / "study.json")["evaluation"]
    if len(entries) != 70 or hashlib.sha256((json.dumps(entries, indent=2) + "\n").encode()).hexdigest() != SCHEDULE_SHA:
        raise ValueError("The development schedule changed")
    release = read(PPO / f"round-{ROUND}/complete.json")
    if ((release["round"], release["checkpoint_step"], release["checkpoint_sha256"]) != (ROUND, STEP, WEIGHTS_SHA)
            or sha(PPO / WEIGHTS) != WEIGHTS_SHA):
        raise ValueError("The round-512 weights differ from the sealed training record")
    return evaluator, entries


def play():
    """Runs inside the game namespace."""
    evaluator, entries = verified_inputs()
    evaluator.play_fixtures(ROOT / ARM, entries, ARM, WEIGHTS, STEP, WEIGHTS_SHA)


def arena_free():
    with ARENA.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True


def controller():
    """Runs outside the namespace. Waits for self-play and any other arena job to be over."""
    _, entries = verified_inputs()
    marker = ROOT / ARM / "complete.json"
    with (ROOT / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not marker.exists():
            service = subprocess.run(["systemctl", "--user", "is-active", "brawl-selfplay-256.service"],
                                     capture_output=True, text=True).stdout.strip()
            selfplay = read(SELFPLAY)
            if service != "inactive" or selfplay.get("phase") != "complete" or not arena_free():
                write(ROOT / "status.json", dict(phase="waiting", selfplay_service=service,
                                                  selfplay=selfplay, time=time.time()))
                time.sleep(30)
                continue
            write(ROOT / "status.json", dict(phase="playing", total=len(entries), time=time.time()))
            subprocess.run(["sudo", "-n", "ip", "netns", "exec", "brawl-local-matches", "sudo", "-nu", "user", "-H",
                            "env", "OPENBLAS_NUM_THREADS=1", "OMP_NUM_THREADS=1", "MKL_NUM_THREADS=1",
                            "PYTHONUNBUFFERED=1", sys.executable, __file__, "play"], check=True)
        receipt = read(marker)
        if (receipt["games"], receipt["checkpoint_sha256"]) != (len(entries), WEIGHTS_SHA):
            raise ValueError("Invalid completion receipt")
        write(ROOT / "status.json", dict(phase="complete", games=receipt["games"], time=time.time()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["check", "controller", "play"])
    args = parser.parse_args()
    if args.phase == "check":
        _, checked = verified_inputs()
        print(f"{len(checked)} development games, checkpoint {WEIGHTS_SHA}")
    else:
        {"controller": controller, "play": play}[args.phase]()
