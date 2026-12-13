"""Score two frozen policies using the existing Boat evaluators. Run inside the offline namespace."""
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PPO = BASE / "ppo-bots-20261128"
PILOT = BASE / "ppo4096-followup-20261202"
PARENT = PPO / "round-512/policy.pt"
CHILD = PILOT / "update-32/policy.pt"
PLAN_SHA = "4e2ad121d51dbd94e4310b2642090a28fe555e55e0f18e6f6e838726656046ef"
ADAPTER = BASE / "chosen-followup-20261201/common_evaluation.py"
TASKS = ("duel", "dummy-ppo4096", "dummy-selfplay", "chosen-ppo4096", "chosen-selfplay")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs():
    plan = read(HERE / "schedule.json")
    if sha(HERE / "schedule.json") != PLAN_SHA or read(PILOT / "selfplay-status.json")["trained"] != 256:
        raise ValueError("Unrecognized fixtures or unfinished training")
    for cp, key, step in [(PARENT, "parent", 78104), (CHILD, "child", 79574)]:
        rec = read(cp.parent / "complete.json")
        if sha(cp) != plan[key] or (rec["checkpoint_sha256"], rec["checkpoint_step"]) != (plan[key], step):
            raise ValueError(f"Policy differs from its training receipt: {cp}")
    return plan


def play_duel(plan, folder, *, child_step=79574):
    if sha(PILOT / "selfplay.py") != "05201c5dd86ca7ba51570b383a0b2222e16d36ac5b3a277cd22a28cffc1df90b":
        raise ValueError("Dual-policy evaluator changed")
    sys.path.insert(0, str(PILOT))
    import selfplay as sp
    import rolling_eval_4096 as rolling
    import shared_policy
    import torch
    from brawl_lab import state_play_cpu
    if sha(Path(rolling.__file__)) != "3aba1decbc3661e0fd57d0304d2d42ce57ebde1bfbb433f78b16708651863c68":
        raise ValueError("Rolling evaluator changed")
    entries = plan["suites"]["duel"]
    base_player = state_play_cpu.CpuPlayer
    rolling.checked_write(folder / "schedule.json", entries)

    def benchmark(runner, task, spec):
        arm = next(a for a in spec["arms"] if a["name"] == task.arm)
        lanes = sp.make_lanes(runner, spec)
        learner = shared_policy.prepare(CHILD, runner.REPO)
        other = sp.prepare_opponent(runner.REPO)
        weights = torch.load(PARENT, map_location="cpu", weights_only=True, mmap=True)
        original_validate = runner.validate

        def validate(area, fixtures, policy, config):
            rows = original_validate(area, fixtures, policy, config)
            for entry, row in zip(fixtures, rows, strict=True):
                sp.opponent_audit(area, entry, row, weights, plan["parent"])
            return rows

        runner.validate = validate
        sp.install_players(shared_policy, state_play_cpu, base_player, other, CHILD, entries, plan["parent"])
        ref = next((PPO / "train-512").glob("diagnostics/*/BrawlhallaAirBoat1/autoplay.json")).parent
        jobs = []
        for i, entry in enumerate(entries):
            group, lane = i // 8 + 1, f"BrawlhallaAirBoat{i%8+1}"
            config = read(ref / "autoplay.json")
            config["schedule"] = [entry]
            config["policy"].update(two_policies=True, entity_index=entry["policy_slot"])
            trial = folder / f"final-{group:02}" / "diagnostics/rolling"
            jobs.append(rolling.Fixture(group, lane, entry, (json.dumps(config, indent=2)+"\n").encode(),
                                        (ref/"warp.json").read_bytes(), trial))
        env = dict(os.environ, DISPLAY=":0", WINEPREFIX=str(runner.WINE), SteamAppId="291550", SteamGameId="291550",
                   WINEDEBUG="-all", BRAWL_GAME_YIELD="0")
        rolling.run_queue(runner, jobs, lanes, CHILD, learner, env, shared_policy, arm, spec, entries, folder)

    runpy.run_path(str(PPO/"collect.py"))["collect"](
        "frozen-duel", folder=folder, parent_sha=plan["child"], checkpoint=CHILD, step=child_step,
        instances=8, label="selfplay-vs-parent", schedule_sha=sha(folder/"schedule.json"),
        source=BASE/"success-weighted-20261126/resume-20261125/run-shared.py",
        runner_sha="b0b1021c88aaf4dd873e1e19df48e1c8c72edd71f095fdcab548a4eaf66c4b40", rolling_benchmark=benchmark)
    receipts = list(folder.glob("final-*/diagnostics/rolling/*/accepted.json"))
    if len(receipts) != len(entries) or not all((p.parent/"opponent-parity.json").exists() for p in receipts):
        raise ValueError("Missing two-player receipts")
    rolling.checked_write(folder/"complete.json", dict(games=len(entries), checkpoint_sha256=plan["child"],
                                                       schedule_sha256=sha(folder/"schedule.json")))


def play(task):
    plan = inputs()
    folder = HERE / task / "games"
    folder.mkdir(parents=True, exist_ok=True)
    if task == "duel":
        play_duel(plan, folder)
        return
    if sha(ADAPTER) != "e4461dde41c7f7a95b1d83babbb4caaacd3b1676cb304eeeab0a09e4812c1a8a":
        raise ValueError("Original bot evaluator changed")
    spec = importlib.util.spec_from_file_location("bot_evaluator", ADAPTER)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    test, arm = task.split("-")
    child = arm == "selfplay"
    adapter.play_fixtures(folder, plan["suites"][test], "transfer-"+arm, str(CHILD if child else PARENT),
                          79574 if child else 78104, plan["child" if child else "parent"],
                          rolling_name="rolling_eval_4096",
                          rolling_sha="3aba1decbc3661e0fd57d0304d2d42ce57ebde1bfbb433f78b16708651863c68")


def main():
    if subprocess.check_output(["ip","route"]).strip() or len(subprocess.check_output(["ip","-o","link"]).splitlines()) != 1:
        raise RuntimeError("Arena namespace must contain only loopback")
    if len(sys.argv) > 1:
        play(sys.argv[1])
        return
    plan = inputs()
    with (HERE/"controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for task in TASKS:
            folder = HERE/task/"games"
            if not (folder/"complete.json").exists():
                print(f"{time.time():.1f} Starting {task}", flush=True)
                subprocess.run([sys.executable, __file__, task], check=True)
            receipt = read(folder/"complete.json")
            key = "parent" if task.endswith("ppo4096") else "child"
            wanted = plan["suites"][task.split("-")[0]]
            if (receipt["games"],receipt["checkpoint_sha256"]) != (len(wanted),plan[key]) or read(folder/"schedule.json") != wanted:
                raise ValueError(f"Invalid {task} completion")
        print("All 180 frozen fixtures accepted.", flush=True)


if __name__ == "__main__":
    main()
