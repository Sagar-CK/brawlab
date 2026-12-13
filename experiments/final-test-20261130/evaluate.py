"""Run the reserved final bank on the existing offline Boat evaluator."""
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
from collections import Counter

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
STUDY = BASE / "ppo-bots-20261128"
LEVELS = (1, 3, 4, 5, 6, 7, 8)
BANK_SHA = "7399de2f435ef448e30f4f7f93816aba515d7e0ed268861126ca888dda547bac"
ROLLING_SHA = "53111a65e09c03ca99ca3c611ee1740762969b521cf149696abbe74d4b3df9f8"
RUNNER_SHA = "b0b1021c88aaf4dd873e1e19df48e1c8c72edd71f095fdcab548a4eaf66c4b40"
ARMS = {
    "imitation": ("parent.pt", 54573, "b23cb18ea5281dbc80f32ed99eca93cdd31e29408645d51f7d99ecafdc15d9c9"),
    "ppo2048": ("round-256/policy.pt", 67582, "13d22cee912d67738c8db6965b537c98dc9f3cba3e430b3aa829bf5fa284b7e7"),
}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def freeze(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError(f"Changed frozen data in {path}")
    else:
        write(path, data)


def key(row):
    return row["setup_id"], row["policy_slot"]


def schedule(bank_path):
    if sha(bank_path) != BANK_SHA:
        raise ValueError("Final bank hash differs from the reserved file")
    bank = read(bank_path)
    settings = ("game_build", "cadence_ms", "lives", "match_limit_ms", "action_mode", "temperature", "draw_score")
    if tuple(bank[k] for k in settings) != ("b4352ef2a1c9", 16, 3, 480000, "sample", 1.0, 0.5):
        raise ValueError("Final bank has unexpected game settings")
    by_key = {key(row): row for row in bank["setups"]}
    ordered = []
    for setup in range(50):
        for i, level in enumerate(LEVELS):
            for slot in ((0, 1) if (setup + i) % 2 == 0 else (1, 0)):
                row = by_key[f"final-{level}-{setup:02d}", slot]
                difficulty = [level, level]
                difficulty[slot] = 8
                ordered.append(dict(row, difficulty=difficulty, benchmark="final-size-pilot-20261115",
                                    match_limit_ms=bank["match_limit_ms"]))
    if len(by_key) != len(bank["setups"]) or set(by_key) != set(map(key, ordered)):
        raise ValueError("Final schedule must use the entire reserved bank exactly once per arm")
    return ordered


def play(block, arm):
    folder = ROOT / f"block-{block:02d}" / arm
    approved = read(ROOT / "schedule.json")[(block - 1) * 70:block * 70]
    checkpoint, step, checksum = ARMS[arm]
    play_fixtures(folder, approved, arm, checkpoint, step, checksum)


def play_fixtures(folder, approved, arm, checkpoint, step, checksum,
                  rolling_name="rolling_eval_2048", rolling_sha=ROLLING_SHA):
    folder.mkdir(parents=True, exist_ok=True)
    freeze(folder / "schedule.json", approved)
    sys.path.insert(0, str(BASE / "same-day-evaluator"))
    sys.path.insert(0, str(STUDY))
    rolling = importlib.import_module(rolling_name)
    if sha(Path(rolling.__file__)) != rolling_sha:
        raise ValueError("Rolling evaluator changed")
    from brawl_lab import state_play_cpu
    engine = STUDY / "tick-inputs-v1"
    tick = read(STUDY / "tick-inputs-enabled.json")
    for name, digest in tick["sha256"].items():
        if sha(engine / name) != digest:
            raise ValueError(f"Changed input packer {name}")
    runpy.run_path(str(engine / "tick_inputs.py"))["install"](state_play_cpu, engine / "libtick_inputs.so")
    freeze(folder / "tick-inputs-enabled.json", tick)

    def benchmark(runner, task, spec):
        import shared_policy
        if (subprocess.check_output(["ip", "route"]).strip()
                or subprocess.check_output(["ip", "-o", "link"]).count(b"\n") != 1
                or subprocess.run(["pgrep", "-ix", "Brawlhalla.exe"], capture_output=True).returncode != 1
                or subprocess.run(["pgrep", "-ix", "steam.exe"], capture_output=True).returncode != 0):
            raise RuntimeError("Offline arena preflight failed")
        arm_spec = next(a for a in spec["arms"] if a["name"] == task.arm)
        cp = Path(arm_spec["checkpoint"])
        templates = rolling.fixtures(STUDY, read(STUDY / "study.json")["evaluation"])
        if rolling.config_digest(templates) != read(STUDY / "rolling-eval2048-enabled.json")["config_sha256"]:
            raise ValueError("Reference arena settings changed")
        lanes = {name: (app, area) for name, app, area in runner.lanes(8, spec)}
        template = {j.lane: j for j in templates if j.group == 1}
        jobs = []
        for i, entry in enumerate(approved):
            lane = f"BrawlhallaAirBoat{i % 8 + 1}"
            group = i // 8 + 1
            cfg = json.loads(template[lane].config)
            cfg["schedule"] = [entry]
            config = (json.dumps(cfg, indent=2) + "\n").encode()
            trial = folder / f"final-{group:02d}" / "diagnostics" / "rolling"
            jobs.append(rolling.Fixture(group, lane, entry, config, template[lane].warp, trial))
        freeze(folder.parent / "config.json", {"schedule_and_config_sha256": rolling.config_digest(jobs)})
        env = dict(os.environ, DISPLAY=":0", WINEPREFIX=str(runner.WINE), SteamAppId="291550",
                   SteamGameId="291550", WINEDEBUG="-all", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1", PYTHONPATH=str(runner.REPO), BRAWL_GAME_YIELD="1")
        model = shared_policy.prepare(cp, runner.REPO)
        rolling.run_queue(runner, jobs, lanes, cp, model, env, shared_policy, arm_spec, spec, approved, folder)

    with (STUDY / "spectator.lock").open("a") as spectator:
        fcntl.flock(spectator, fcntl.LOCK_SH)
        runpy.run_path(str(STUDY / "collect.py"))["collect"](
            "final", folder=folder, parent_sha=checksum, checkpoint=STUDY / checkpoint, step=step,
            instances=8, label=arm, schedule_sha=sha(folder / "schedule.json"),
            source=BASE / "success-weighted-20261126/resume-20261125/run-shared.py",
            runner_sha=RUNNER_SHA, rolling_benchmark=benchmark)
    receipts = list(folder.glob("final-*/diagnostics/rolling/result.json"))
    rows = [row for path in receipts for row in read(path)["matches"]]
    if len(receipts) != (len(approved) + 7) // 8 or len(rows) != len(approved) or set(map(key, rows)) != set(map(key, approved)):
        raise ValueError("Incomplete block")
    freeze(folder / "complete.json", {"games": len(approved), "checkpoint_sha256": checksum,
                                      "schedule_sha256": sha(folder / "schedule.json")})


def controller():
    entries = schedule(ROOT / "final-bank.json")
    previous = read(STUDY / "through-2048.json")
    seen = {r["seed"] for batch in previous["train_rounds"] for r in batch}
    seen.update(r["seed"] for r in read(ROOT / "development-bank.json")["setups"])
    if seen.intersection(r["seed"] for r in entries):
        raise ValueError("A final seed appeared in training or development")
    for checkpoint, _, digest in ARMS.values():
        if sha(STUDY / checkpoint) != digest:
            raise ValueError("Selected policy hash differs")
    freeze(ROOT / "schedule.json", entries)
    accepted = Counter()
    for block in range(1, 11):
        for arm in (list(ARMS) if block % 2 else list(reversed(ARMS))):
            folder = ROOT / f"block-{block:02d}" / arm
            if not (folder / "complete.json").is_file():
                write(ROOT / "status.json", dict(phase="playing", block=block, arm=arm, completed=dict(accepted),
                                                  total=1400, time=time.time()))
                subprocess.run([sys.executable, __file__, "block", str(block), arm], check=True)
            expected = ARMS[arm][2]
            receipt = read(folder / "complete.json")
            if receipt["games"] != 70 or receipt["checkpoint_sha256"] != expected:
                raise ValueError("Invalid completed block")
            accepted[arm] += 70
    write(ROOT / "status.json", dict(phase="complete", completed=dict(accepted), total=1400, time=time.time()))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "block":
        play(int(sys.argv[2]), sys.argv[3])
    elif len(sys.argv) == 1:
        with (ROOT / "controller.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            controller()
    else:
        raise SystemExit("Unexpected arguments")
