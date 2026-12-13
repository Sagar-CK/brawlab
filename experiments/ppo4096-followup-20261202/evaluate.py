"""Evaluate the PPO 4,096 checkpoint on the 700-game test bank."""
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
ORIGINAL = BASE / "final-test-20261130"
COMMON = BASE / "chosen-followup-20261201/common_evaluation.py"
COMMON_SHA = "e4461dde41c7f7a95b1d83babbb4caaacd3b1676cb304eeeab0a09e4812c1a8a"
WEIGHTS = "round-512/policy.pt"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verified_inputs():
    plan = read(ROOT / "evaluation.json")
    if sha(COMMON) != COMMON_SHA:
        raise ValueError("The original evaluator adapter changed")
    spec = importlib.util.spec_from_file_location("frozen_evaluator", COMMON)
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    checkpoint = plan["checkpoint"]
    bank = ORIGINAL / "final-bank.json"
    entries = evaluator.schedule(bank)
    if (sha(bank) != plan["bank_sha256"] or sha(ORIGINAL / "schedule.json") != plan["ordered_schedule_sha256"]
            or entries != read(ORIGINAL / "schedule.json") or len(entries) != 700):
        raise ValueError("The original 700-game schedule changed")
    if (sha(PPO / WEIGHTS) != checkpoint["checkpoint_sha256"]
            or read(PPO / "round-512/complete.json")["checkpoint_step"] != checkpoint["checkpoint_step"]):
        raise ValueError("The PPO-4096 endpoint changed")
    seen = read(PPO / "through-4096.json")
    used = {r["seed"] for batch in seen["train_rounds"] for r in batch}
    used.update(r["seed"] for r in seen["chosen_comparison"]["fixtures"])
    if used.intersection(r["seed"] for r in entries):
        raise ValueError("Bank overlaps training or fresh Chosen games")
    return evaluator, entries, checkpoint


def run(block):
    evaluator, entries, checkpoint = verified_inputs()
    if block is not None:
        folder = ROOT / f"block-{block:02d}" / "ppo4096"
        evaluator.play_fixtures(folder, entries[(block-1)*70:block*70], "ppo4096", WEIGHTS,
                                checkpoint["checkpoint_step"], checkpoint["checkpoint_sha256"])
        return
    with (ROOT / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for b in range(1, 11):
            folder = ROOT / f"block-{b:02d}" / "ppo4096"
            marker = folder / "complete.json"
            if not marker.exists():
                evaluator.write(ROOT / "status.json", dict(phase="playing", block=b, sealed=(b-1)*70,
                                                            total=700, time=time.time()))
                subprocess.run([sys.executable, __file__, "--block", str(b)], check=True)
            expected = entries[(b-1)*70:b*70]
            receipt = read(marker)
            if (receipt["games"] != 70 or receipt["checkpoint_sha256"] != checkpoint["checkpoint_sha256"]
                    or receipt["schedule_sha256"] != sha(folder / "schedule.json")
                    or read(folder / "schedule.json") != expected):
                raise ValueError(f"Inconsistent completion receipt at block {b}")
        evaluator.write(ROOT / "status.json", dict(phase="complete", sealed=700, total=700, time=time.time()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", type=int, choices=range(1, 11))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        _, checked, endpoint = verified_inputs()
        print(f"{len(checked)} fixtures, checkpoint {endpoint['checkpoint_sha256']}")
    else:
        run(args.block)
