"""Play frozen fixtures on their original eight lanes, refilling each lane independently."""

from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def checked_write(path, obj):
    if path.exists():
        if read(path) != obj:
            raise ValueError(f"changed frozen evidence: {path}")
    else:
        write(path, obj)


@dataclass
class Fixture:
    group: int
    lane: str
    entry: dict
    config: bytes
    warp: bytes
    trial: Path

    @property
    def area(self):
        return self.trial / self.lane


def fixtures(root, schedule, phase="eval1024"):
    """Reuse the boot and game configuration bytes of each accepted 512-game matchup."""
    jobs = []
    for group in range(1, 10):
        prior = root / f"eval512-{group:02d}"
        [receipt] = prior.glob("diagnostics/*/result.json")
        result = read(receipt)
        plan = read(receipt.with_name("plan.json"))
        expected = schedule[8 * (group - 1) : 8 * group]
        if read(prior / "schedule.json") != expected or result["instances"] != len(expected):
            raise ValueError("512-game fixture group differs")
        entries = []
        for i, ([entry], row) in enumerate(zip(plan["assignments"], result["matches"], strict=True), 1):
            lane = f"BrawlhallaAirBoat{i}"
            ref = receipt.parent / lane
            config, warp = (ref / "autoplay.json").read_bytes(), (ref / "warp.json").read_bytes()
            if (
                json.loads(config)["schedule"] != [entry]
                or json.loads(config)["matches"] != 1
                or read(ref / "matches" / row["file"])["config"]["entry"] != entry
            ):
                raise ValueError("512-game lane identity differs")
            trial = root / f"{phase}-{group:02d}" / "diagnostics" / "adaptive-ppo-rolling"
            jobs.append(Fixture(group, lane, entry, config, warp, trial))
            entries.append(entry)
        key = lambda e: (e["setup_id"], e["policy_slot"])
        if sorted(entries, key=key) != sorted(expected, key=key):
            raise ValueError("512-game assignments differ from the frozen evaluation")
    if len({(j.entry["setup_id"], j.entry["policy_slot"]) for j in jobs}) != len(jobs) or len(jobs) != 70:
        raise ValueError("incomplete frozen evaluation")
    return jobs


def config_digest(jobs):
    h = hashlib.sha256()
    for job in jobs:
        for data in (job.lane.encode(), job.config, job.warp):
            h.update(len(data).to_bytes(4, "big"))
            h.update(data)
    return h.hexdigest()


def accept(runner, job, arm, spec):
    area = job.area
    if (area / "autoplay.json").read_bytes() != job.config or (area / "warp.json").read_bytes() != job.warp:
        raise ValueError("game settings differ from the reference")
    [row] = runner.validate(area, [job.entry], arm, spec)
    if row["applied_match"] != 1:
        raise ValueError("recorded controls differ from applied controls")
    write(area / "accepted.json", dict(checkpoint=arm["sha256"], row=row, finished=time.time()))


def resume_lane(runner, job, area, arm, spec):
    # A service restart can land between game exit, moving its directory, and
    # sealing its audit. Finish that audit before considering another attempt.
    owner = dict(checkpoint=arm["sha256"], group=job.group, entry=job.entry)
    if area is not None and area.exists():
        if not (area / "rolling-owner.json").exists() or read(area / "rolling-owner.json") != owner:
            raise RuntimeError(f"another run owns {area}")
        if job.area.exists():
            raise RuntimeError(f"two copies of {job.entry['setup_id']} on {job.lane}")
        area.rename(job.area)
    if not job.area.exists():
        return False
    if read(job.area / "rolling-owner.json") != owner:
        raise RuntimeError("checkpoint or fixture changed on resume")
    if (job.area / "accepted.json").exists():
        sealed = read(job.area / "accepted.json")
        if sealed["checkpoint"] != arm["sha256"]:
            raise ValueError("accepted checkpoint changed")
        return True
    if list((job.area / "matches").glob("*.json")):
        accept(runner, job, arm, spec)
        return True
    # Keep an interrupted boot's evidence outside the accepted archive.
    failed = job.trial.parents[1] / "interrupted"
    failed.mkdir(exist_ok=True)
    job.area.rename(failed / f"{job.lane}-{time.time_ns()}")
    return False


class Playing:
    def __init__(self, runner, job, app, area, cp, model, env, shared, arm):
        self.job, self.area = job, area
        self.stack = ExitStack()
        self.started = time.time()
        area.mkdir(exist_ok=False)
        try:
            write(
                area / "rolling-owner.json", dict(checkpoint=arm["sha256"], group=job.group, entry=job.entry)
            )
            (area / "autoplay.json").write_bytes(job.config)
            (area / "warp.json").write_bytes(job.warp)
            bridge_args = [
                "--checkpoint",
                cp,
                "--bridge",
                area / "policy",
                "--as-level",
                "8",
                "--mode",
                "sample",
                "--temperature",
                "1",
                "--seed",
                "0",
                "--threads",
                "1",
                "--device",
                "cpu",
                "--dump-features",
                "--first-four-powers",
            ]
            self.bridge = shared.Bridge(
                bridge_args,
                cp,
                model,
                runner.REPO,
                env,
                self.stack.enter_context((area / "bridge.log").open("w")),
            )
            self.stack.callback(runner.stop_child, self.bridge)
            self.game = subprocess.Popen(
                ["wine", "./Brawlhalla.exe", "-forceoffline"],
                cwd=app,
                env=env,
                stdout=self.stack.enter_context((area / "game.log").open("w")),
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self.stack.callback(runner.stop_child, self.game)
        except BaseException:
            self.stack.close()
            raise

    def poll(self, runner):
        try:
            status = read(self.area / "status.json")
        except (FileNotFoundError, json.JSONDecodeError):
            status = {}
        if (
            (self.area / "STOP").exists()
            or time.time() - self.started >= 3600
            or status.get("errors", 0)
            and (status["errors"] != 1 or status.get("last_error") != runner.DIAGNOSTIC_MENU)
        ):
            raise RuntimeError(f"{self.job.lane} stopped or failed: {status.get('last_error')}")
        rc = self.game.poll()
        if rc not in (None, 0) or self.bridge.poll() not in (None, 0):
            raise RuntimeError(f"{self.job.lane} game/bridge exit {rc}/{self.bridge.poll()}")
        return rc == 0

    def finish(self, runner, arm, spec):
        self.stack.close()
        if self.bridge.returncode != 0:
            raise RuntimeError(f"{self.job.lane} bridge failed to flush")
        self.area.rename(self.job.area)
        accept(runner, self.job, arm, spec)


def publish_group(group, arm):
    trial = group[0].trial
    if (trial / "result.json").exists():
        return
    proofs = [read(job.area / "accepted.json") for job in group]
    if any(p["checkpoint"] != arm["sha256"] for p in proofs):
        raise ValueError("checkpoint mismatch in group")
    rows = [p["row"] for p in proofs]
    elapsed = max(p["finished"] for p in proofs) - min(
        (job.area / "rolling-owner.json").stat().st_mtime for job in group
    )
    write(
        trial / "result.json",
        dict(
            arm=arm["name"],
            instances=len(group),
            diagnostic_matches=len(group),
            wall_seconds_including_game_startup=elapsed,
            games_per_hour=len(group) * 3600 / elapsed,
            counted_study_games=0,
            matches=rows,
        ),
    )


def benchmark(runner, task, spec):
    import shared_policy

    root = runner.OUT.parent
    if (
        subprocess.check_output(["ip", "route"]).strip()
        or subprocess.check_output(["ip", "-o", "link"]).count(b"\n") != 1
        or subprocess.run(["pgrep", "-ix", "Brawlhalla.exe"], capture_output=True).returncode != 1
        or subprocess.run(["pgrep", "-ix", "steam.exe"], capture_output=True).returncode != 0
    ):
        raise RuntimeError("offline evaluator preflight failed")
    arm = next(a for a in spec["arms"] if a["name"] == task.arm)
    phase, round_no = {"ppo-eval1024-128": ("eval1024", 128),
                       "ppo-eval2048-256": ("eval2048", 256)}[arm["name"]]
    cp = root / f"round-{round_no}" / "policy.pt"
    if cp != Path(arm["checkpoint"]) or runner.sha(cp) != arm["sha256"]:
        raise ValueError("sealed evaluation weights differ")
    schedule = read(root / "study.json")["evaluation"]
    jobs = fixtures(root, schedule, phase)
    if config_digest(jobs) != read(root / "rolling-eval-enabled.json")["config_sha256"]:
        raise ValueError("512-game arena settings changed")
    # Use the eight original lane identities even if the controller attaches at the last group of six.
    lane_dirs = {name: (app, area) for name, app, area in runner.lanes(8, spec)}
    env = dict(
        os.environ,
        DISPLAY=":0",
        WINEPREFIX=str(runner.WINE),
        SteamAppId="291550",
        SteamGameId="291550",
        WINEDEBUG="-all",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
        PYTHONPATH=str(runner.REPO),
        BRAWL_GAME_YIELD="1",
    )
    model = shared_policy.prepare(cp, runner.REPO)
    run_queue(runner, jobs, lane_dirs, cp, model, env, shared_policy, arm, spec, schedule, root)


def run_queue(runner, jobs, lane_dirs, cp, model, env, shared_policy, arm, spec, schedule, root):
    groups = [[j for j in jobs if j.group == g] for g in range(1, max(j.group for j in jobs) + 1)]
    pending = {name: [] for name in lane_dirs}
    done = set()
    for g, group in enumerate(groups, 1):
        trial = group[0].trial
        work = trial.parents[1]
        if any(p.parent != trial for p in work.glob("diagnostics/*/result.json")):
            raise ValueError("another evaluator has already accepted this group")
        trial.mkdir(parents=True, exist_ok=True)
        checked_write(work / "schedule.json", schedule[(g - 1) * 8 : g * 8])
        if (root / "tick-inputs-enabled.json").exists():
            checked_write(work / "tick-inputs.json", read(root / "tick-inputs-enabled.json"))
        checked_write(
            trial / "plan.json",
            dict(
                arm=arm["name"],
                instances=len(group),
                assignments=[[j.entry] for j in group],
                shared_policy=True,
                yield_game=True,
                study_games_counted=0,
            ),
        )
        for j in group:
            # During recovery, a live-directory remnant belongs to at most one group per lane.
            area = lane_dirs[j.lane][1]
            if area.exists() and (
                (area / "rolling-owner.json").exists() and read(area / "rolling-owner.json")["group"] != g
            ):
                area = None
            if resume_lane(runner, j, area, arm, spec):
                done.add((g, j.lane))
            else:
                pending[j.lane].append(j)
        if all((g, j.lane) in done for j in group):
            publish_group(group, arm)
        elif (trial / "result.json").exists():
            raise ValueError("group receipt exists without its accepted fixtures")
    # Each fixture keeps its original lane even when it waits for memory.
    max_active = int(os.environ["BRAWL_SP_ROLLOUT_LANES"])
    if not 1 <= max_active <= len(lane_dirs):
        raise ValueError("Invalid rollout concurrency")
    active = {}
    try:
        while len(done) < len(jobs):
            stats = runner.resources()
            if (
                stats["available_gib"] < 1.5
                or stats["memory_full_stall_pct"] > 2
                or stats["free_disk_gib"] < 25
            ):
                raise RuntimeError(f"evaluator resource floor reached: {stats}")
            if any((j.trial.parents[1] / "STOP").exists() for j in jobs):
                raise RuntimeError("manual STOP present")
            for name, (app, area) in lane_dirs.items():
                game = active.get(name)
                if game and game.poll(runner):
                    game.finish(runner, arm, spec)
                    done.add((game.job.group, name))
                    group = groups[game.job.group - 1]
                    if all((j.group, j.lane) in done for j in group):
                        publish_group(group, arm)
                    del active[name]
                if name not in active and pending[name] and len(active) < max_active:
                    job = pending[name].pop(0)
                    active[name] = Playing(runner, job, app, area, cp, model, env, shared_policy, arm)
            write(
                root / f"rolling-{jobs[0].trial.parents[1].name.split('-')[0]}.json",
                dict(
                    accepted=len(done),
                    total=len(jobs),
                    active=len(active),
                    checkpoint=arm["sha256"],
                    time=time.time(),
                ),
            )
            if active:
                time.sleep(1)
    finally:
        for game in active.values():
            game.stack.close()
