"""Continue the verified pilot on Boat, then score its frozen endpoint."""
import argparse
import fcntl
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
PILOT = BASE / "ppo4096-followup-20261202"
BOT = BASE / "ppo-bots-20261128"
TRANSFER = BASE / "selfplay-transfer-20261204"
PLAN_SHA = "765f11c225f15c3132d94e1c1a4ddd8ecb5d08f44519dcecb02574c0ccfe7ec6"
FIRST, LAST = 33, 64
SUITES = ("duel", "dummy", "chosen", "development")
sys.path.insert(0, str(PILOT))
import selfplay as pilot
from evaluate import read, sha


def bound(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Unexpected digest for {path}")


def inputs():
    bound(ROOT/"schedule.json", PLAN_SHA)
    plan = read(ROOT/"schedule.json")
    bound(PILOT/"selfplay.py", "05201c5dd86ca7ba51570b383a0b2222e16d36ac5b3a277cd22a28cffc1df90b")
    bound(PILOT/"selfplay.json", plan["previous_selfplay_sha256"])
    bound(TRANSFER/"schedule.json", plan["previous_transfer_sha256"])
    bound(PILOT/"update-32/complete.json", plan["parent_receipt"])
    pilot.ROOT = ROOT
    pilot.PARENT = ROOT/"update-32/policy.pt"
    bound(pilot.PARENT, plan["parent"])
    bound(ROOT/"update-32/optimizer.pt", plan["optimizer"])
    bound(ROOT/"selfplay.swf", pilot.RUNTIME_SHA)
    bound(ROOT/"modules/training/state_v6.py", pilot.TRAINING_POLICY_SHA)
    previous = read(PILOT/"selfplay.json")
    bound(BOT/"through-4096.json", previous["previous_plan_sha256"])
    bound(BOT/"parent.pt", previous["reference_sha256"])
    if (read(PILOT/"selfplay-status.json")["trained"] != 256
            or [len(r) for r in plan["rounds"]] != [8]*32
            or [len(plan["suites"][key]) for key in SUITES] != [100,20,20,70]):
        raise ValueError("Incorrect study size or incomplete parent")
    # The original trainer indexes the entire PPO chain, including both self-play blocks.
    training = dict(rounds=previous["rounds"]+plan["rounds"], checkpoint={"checkpoint_sha256":plan["parent"]})
    return plan, training


def evaluate(suite, plan):
    if subprocess.check_output(["ip","route"]).strip() or len(subprocess.check_output(["ip","-o","link"]).splitlines()) != 1:
        raise RuntimeError("Evaluation requires the offline namespace")
    child, _, receipt = pilot.source(LAST+1)
    if receipt["round"] != 512+LAST:
        raise ValueError("Unexpected final checkpoint round")
    digest, step = receipt["checkpoint_sha256"], receipt["checkpoint_step"]
    entries = plan["suites"][suite]
    folder = ROOT / "evaluation" / suite / "games"
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder/"complete.json").exists():
        import transfer_evaluator as ev
        ev.CHILD, ev.PARENT = child, pilot.PARENT
        if suite == "duel":
            ev.play_duel(dict(suites={"duel":entries}, parent=plan["parent"], child=digest), folder, child_step=step)
        else:
            bound(ev.ADAPTER, "e4461dde41c7f7a95b1d83babbb4caaacd3b1676cb304eeeab0a09e4812c1a8a")
            spec = importlib.util.spec_from_file_location("bot_evaluator", ev.ADAPTER)
            adapter = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(adapter)
            # Match the evaluator, lane configuration and fixtures of the archived baseline in each suite.
            ref = (TRANSFER/"development-selfplay" if suite=="development" else TRANSFER/(suite+"-selfplay"))
            if read(ref/"games/schedule.json") != entries or read(ref/"games/complete.json")["checkpoint_sha256"] != plan["parent"]:
                raise ValueError("Reference fixture or checkpoint differs")
            adapter.freeze(folder.parent/"config.json", read(ref/"config.json"))
            options = {} if suite=="development" else dict(rolling_name="rolling_eval_4096",
                       rolling_sha="3aba1decbc3661e0fd57d0304d2d42ce57ebde1bfbb433f78b16708651863c68")
            adapter.play_fixtures(folder, entries, "sp512-"+suite, str(child), step, digest, **options)
    if read(folder/"schedule.json") != entries or read(folder/"complete.json") != dict(
            games=len(entries), checkpoint_sha256=digest, schedule_sha256=sha(folder/"schedule.json")):
        raise ValueError("Endpoint evaluation receipts differ")


def run_phase(phase, index, budget):
    args = [sys.executable, __file__, phase, str(index)]
    if phase in ("rollout","evaluate"):
        args = ["sudo","-n","ip","netns","exec","brawl-local-matches","sudo","-nu","user","-H","env",
                "OPENBLAS_NUM_THREADS=1","OMP_NUM_THREADS=1","MKL_NUM_THREADS=1", *args]
    left = budget["deadline"] - time.time()
    if left <= 0:
        raise RuntimeError("Phase has reached its time allowance")
    subprocess.run(args, check=True, timeout=left)


def controller(plan):
    budget = read(ROOT/"budget.json")
    if budget["deadline"] - budget["start"] > 22*3600:
        raise ValueError("Invalid time allowance")
    def status(phase, n, trained):
        pilot.write(ROOT/"status.json", dict(phase=phase, current=n, sealed=trained, target=512, time=time.time()))
    with (ROOT/"controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for n in range(FIRST,LAST+1):
            cp, _, prev = pilot.source(n)
            marker = ROOT/f"update-{n:02d}/complete.json"
            if not marker.exists():
                for phase in ("rollout","update"):
                    status(phase, n, (n-1)*8)
                    run_phase(phase, n, budget)
            _, _, current = pilot.source(n+1)
            if (current["round"] != 512+n or current["opponent_sha256"] != plan["parent"] or current["games"] != 8
                    or current["parent_sha256"] != prev["checkpoint_sha256"]
                    or current["checkpoint_step"] != prev["checkpoint_step"]+current["policy_updates"]):
                raise ValueError(f"Checkpoint continuity failed at round {n}")
        for suite in SUITES:
            status("evaluation", suite, 512)
            run_phase("evaluate", suite, budget)
        status("complete", None, 512)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=["check","controller","rollout","update","evaluate"])
    parser.add_argument("index",nargs="?")
    args=parser.parse_args()
    plan, training = inputs()
    if args.phase=="check":
        print("Verified starting policy, optimizer, recorder, previous schedules, 256 new training games and 210 endpoint games.")
    elif args.phase=="controller":
        controller(plan)
    elif args.phase=="evaluate" and args.index in SUITES:
        evaluate(args.index,plan)
    elif args.phase in ("rollout","update") and int(args.index) in range(FIRST,LAST+1):
        getattr(pilot,args.phase)(int(args.index),training)
    else:
        parser.error("Round or suite outside the frozen plan")
