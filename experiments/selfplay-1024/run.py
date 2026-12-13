"""Continue the sealed self-play chain, then evaluate the final policy on Boat."""
import argparse
import ast
import fcntl
import functools
import importlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
FIRST = BASE / "ppo4096-followup-20261202"
SECOND = BASE / "selfplay-512-20261204"
BOTS = BASE / "ppo-bots-20261128"
ORIGINAL = BASE / "final-test-20261130"
PLAN_SHA = "9925212ddb178479875a759f1300de33b5decd9a6b9f1e77130b88c6d8f73780"
FIRST_ROUND, MIDPOINT, LAST = 65, 96, 128
DUELS = ("duel", "anchor-sp512", "anchor-sp1024")
BANK = tuple(f"bank-{block:02d}" for block in range(1, 11))


def read(path):
    return json.loads(path.read_bytes())


def check(path, wanted):
    with path.open("rb") as stream:
        value = hashlib.file_digest(stream, "sha256").hexdigest()
    if value != wanted:
        raise ValueError(f"Unexpected SHA-256 for {path}")


def load(path, name, digest):
    check(path, digest)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inputs():
    check(ROOT / "schedule.json", PLAN_SHA)
    plan = read(ROOT / "schedule.json")
    check(FIRST / "selfplay.py", "05201c5dd86ca7ba51570b383a0b2222e16d36ac5b3a277cd22a28cffc1df90b")
    sys.path.insert(0, str(FIRST))
    import selfplay as pilot
    pilot.ROOT = ROOT
    check(ROOT / "selfplay.swf", pilot.RUNTIME_SHA)
    check(ROOT / "modules/training/state_v6.py", pilot.TRAINING_POLICY_SHA)
    check(FIRST / "selfplay.json", plan["pilot_plan"])
    check(SECOND / "schedule.json", plan["previous_plan"])
    check(BOTS / "through-4096.json", plan["original_plan"])
    check(ROOT / "update-64/complete.json", plan["parent_receipt"])
    check(ROOT / "update-64/policy.pt", plan["parent"])
    check(ROOT / "update-64/optimizer.pt", plan["optimizer"])
    check(BOTS / "parent.pt", read(FIRST / "selfplay.json")["reference_sha256"])
    check(BOTS / "round-512/policy.pt", plan["ppo"])
    check(ORIGINAL / "schedule.json", plan["bank_schedule"])
    return pilot, plan


def training(pilot, plan, n):
    opponent_round = 64 if n <= MIDPOINT else MIDPOINT
    pilot.PARENT, _, opponent = pilot.source(opponent_round + 1)
    return dict(rounds=read(FIRST/"selfplay.json")["rounds"] + read(SECOND/"schedule.json")["rounds"] + plan["rounds"],
                checkpoint={"checkpoint_sha256": opponent["checkpoint_sha256"]})


def endpoint(pilot, plan, suite, lanes):
    if subprocess.check_output(["ip", "route"]).strip() or len(subprocess.check_output(["ip", "-o", "link"]).splitlines()) != 1:
        raise RuntimeError("Endpoint games require the loopback namespace")
    # Keep the original game, resume and validation code, changing only when a lane starts.
    sys.path.insert(0, str(BOTS))
    module, source_sha = (
        ("rolling_eval_2048", "53111a65e09c03ca99ca3c611ee1740762969b521cf149696abbe74d4b3df9f8")
        if suite in BANK else
        ("rolling_eval_4096", "3aba1decbc3661e0fd57d0304d2d42ce57ebde1bfbb433f78b16708651863c68")
    )
    check(BOTS / (module + ".py"), source_sha)
    rolling = importlib.import_module(module)
    if Path(rolling.__file__).resolve() != BOTS / (module + ".py"):
        raise ValueError("Unexpected endpoint evaluator")
    queue = load(ROOT / "endpoint_queue.py", "endpoint_queue", "4e664a3e2f556a2de97e1fa6f3eb1018fac7c6b5d69a505c8e7c4090a9fc8e8b")
    rolling.run_queue = functools.partial(queue.run_queue, rolling, lanes)
    challenger_n = 64 if suite == "anchor-sp512" else LAST
    child, _, receipt = pilot.source(challenger_n + 1)
    step, digest = receipt["checkpoint_step"], receipt["checkpoint_sha256"]
    if receipt["round"] != 512 + challenger_n:
        raise ValueError("Endpoint round mismatch")
    folder = ROOT / "evaluation" / suite / "games"
    folder.mkdir(parents=True, exist_ok=True)
    if suite in BANK:
        block = int(suite[-2:])
        entries = read(ORIGINAL / "schedule.json")[70*(block-1):70*block]
        adapter = load(BASE/"chosen-followup-20261201/common_evaluation.py", "bot_evaluator",
                       "e4461dde41c7f7a95b1d83babbb4caaacd3b1676cb304eeeab0a09e4812c1a8a")
        adapter.freeze(folder.parent/"config.json", read(ORIGINAL/f"block-{block:02d}/config.json"))
        if not (folder/"complete.json").exists():
            adapter.play_fixtures(folder, entries, "sp1024", str(child), step, digest)
    else:
        direct = suite == "duel"
        entries = plan["duel" if direct else "anchor"]
        opponent = ROOT/"update-64/policy.pt" if direct else BOTS/"round-512/policy.pt"
        opponent_sha = plan["parent" if direct else "ppo"]
        check(opponent, opponent_sha)
        duel = load(SECOND/"transfer_evaluator.py", "duel_evaluator",
                    "49a3d44b0f95193e44a972532dff0563f9b848951c2411b94eb5a0ad85a14576")
        duel.PARENT, duel.CHILD, pilot.PARENT = opponent, child, opponent
        if not (folder/"complete.json").exists():
            duel.play_duel(dict(suites={"duel":entries}, parent=opponent_sha, child=digest), folder, child_step=step)
    if read(folder/"schedule.json") != entries or read(folder/"complete.json") != dict(
            games=len(entries), schedule_sha256=pilot.sha(folder/"schedule.json"), checkpoint_sha256=digest):
        raise ValueError(f"Invalid {suite} receipts")


def retry_on_memory_floor(exc, pilot, cap_file, lanes, context):
    prefix = "evaluator resource floor reached: "
    if not str(exc).startswith(prefix):
        raise exc
    stats = ast.literal_eval(str(exc)[len(prefix):])
    if stats["free_disk_gib"] < 25 or not (stats["available_gib"] < 1.5 or stats["memory_full_stall_pct"] > 2):
        raise exc
    if lanes > 4:
        pilot.write(cap_file, dict(lanes=lanes-1, resources=stats, **context))
    print(str(exc), file=sys.stderr, flush=True)
    sys.exit(os.EX_TEMPFAIL)


def run_phase(phase, index, deadline):
    args = [sys.executable, __file__, phase, str(index)]
    prefix = []
    if phase in ("rollout", "evaluate"):
        prefix = ["sudo", "-n", "ip", "netns", "exec", "brawl-local-matches", "sudo", "-nu", "user", "-H", "env",
                  "OPENBLAS_NUM_THREADS=1", "MKL_NUM_THREADS=1", "OMP_NUM_THREADS=1"]
    left = deadline - time.time()
    if left <= 0:
        raise RuntimeError("Boat allowance exhausted")
    for attempt in range(3):
        limit = [f"BRAWL_SP_ROLLOUT_LANES={7-attempt}"] if phase == "rollout" else []
        command = [*prefix, *limit, *args]
        code = subprocess.run(command, timeout=max(1, deadline-time.time())).returncode
        if code == 0:
            return
        if code != os.EX_TEMPFAIL or attempt == 2 or time.time()+60 >= deadline:
            raise subprocess.CalledProcessError(code, command)
        # Retry only a reported memory-pressure excursion; disk and identity failures stop immediately.
        print("Waiting for memory pressure to settle before resuming missing fixtures.", flush=True)
        time.sleep(30*(attempt+1))


def controller(pilot, plan):
    def available_deadline():
        # Reload an approved extension between phases. A running phase keeps its own timeout.
        budget = read(ROOT/"budget.json")
        if not 0 < budget["deadline"] - budget["started"] <= 34*3600 or budget["hourly_usd"]*34 > 2.50:
            raise ValueError("Invalid Boat allowance")
        return min(budget["deadline"], read(ROOT/"funding.json")["through"])
    def status(phase, current, trained, scored):
        pilot.write(ROOT/"status.json", dict(phase=phase, current=current, trained=trained,
                                             target=1024, evaluated=scored, time=time.time()))
    with (ROOT/"controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for n in range(FIRST_ROUND, LAST+1):
            previous = read(ROOT/f"update-{n-1:02d}/complete.json")
            if not (ROOT/f"update-{n:02d}/complete.json").is_file():
                if available_deadline()-time.time() < 45*60:
                    status("awaiting_funds_or_time", n, (n-1)*8, 0)
                    return
                for phase in ("rollout", "update"):
                    status(phase, n, (n-1)*8, 0)
                    run_phase(phase, n, available_deadline())
            rec = read(ROOT/f"update-{n:02d}/complete.json")
            expected = plan["parent"] if n <= MIDPOINT else read(ROOT/f"update-{MIDPOINT}/complete.json")["checkpoint_sha256"]
            if (rec["round"] != 512+n or rec["games"] != 8 or rec["opponent_sha256"] != expected
                    or rec["parent_sha256"] != previous["checkpoint_sha256"]
                    or rec["checkpoint_step"] != previous["checkpoint_step"]+rec["policy_updates"]):
                raise ValueError(f"Update continuity failed at round {n}")
        scored = 0
        for suite in (*BANK, *DUELS):
            status("evaluation", suite, 1024, scored)
            run_phase("evaluate", suite, available_deadline())
            scored += read(ROOT/"evaluation"/suite/"games/complete.json")["games"]
        if scored != 1000:
            raise ValueError("Endpoint evaluation count differs")
        status("complete", None, 1024, scored)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["check", "controller", "rollout", "update", "evaluate"])
    parser.add_argument("index", nargs="?")
    args = parser.parse_args()
    pilot, plan = inputs()
    if args.phase == "check":
        print("Verified starting weights, optimizer, runtime and fixed schedules.")
    elif args.phase == "controller":
        controller(pilot, plan)
    elif args.phase == "evaluate" and args.index in (*BANK, *DUELS):
        cap_file = ROOT / "endpoint-lane-cap.json"
        lanes = read(cap_file)["lanes"] if cap_file.exists() else 6
        if type(lanes) is not int or not 4 <= lanes <= 6:
            raise ValueError("Invalid saved endpoint concurrency")
        try:
            endpoint(pilot, plan, args.index, lanes)
        except RuntimeError as exc:
            retry_on_memory_floor(exc, pilot, cap_file, lanes, {"suite": args.index})
    elif args.phase in ("rollout", "update") and int(args.index) in range(FIRST_ROUND, LAST+1):
        n = int(args.index)
        if args.phase == "rollout":
            runtime = ROOT / "rollout-runtime"
            check(runtime / "rolling_eval_4096.py", "0829ad0eea4aca8b6e1ffa46f097c16dc2dd520881e9fb52e57ddbb0d15022a5")
            sys.path.insert(0, str(runtime))
            import rolling_eval_4096
            if Path(rolling_eval_4096.__file__).resolve() != runtime / "rolling_eval_4096.py":
                raise RuntimeError("The rollout loaded an unexpected queue")
            cap_file = ROOT / "rollout-lane-cap.json"
            saved_cap = read(cap_file)["lanes"] if cap_file.exists() else 7
            if type(saved_cap) is not int or not 4 <= saved_cap <= 7:
                raise ValueError("Invalid saved rollout concurrency")
            lanes = min(saved_cap, int(os.environ.get("BRAWL_SP_ROLLOUT_LANES", "7")))
            os.environ["BRAWL_SP_ROLLOUT_LANES"] = str(lanes)
        try:
            getattr(pilot, args.phase)(n, training(pilot, plan, n))
        except RuntimeError as exc:
            if args.phase != "rollout":
                raise
            retry_on_memory_floor(exc, pilot, cap_file, lanes, {"round": n})
    else:
        parser.error("Index outside frozen extension")
