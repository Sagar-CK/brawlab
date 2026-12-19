"""Run one control on a dedicated Boat worker. Only game subprocesses enter the offline arena."""
import fcntl
import hashlib
import json
import os
import runpy
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from urllib import error, request

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PPO = BASE / "ppo-bots-20261128"
EVALUATOR = BASE / "chosen-followup-20261201/common_evaluation.py"
LAUNCHER = HERE / "arena-bin" / "wine"
LAUNCHER_SHA = "ff0c8b79d3d4b37d4063ec4b3217ad1025c2fd0142f62057626953e29f5e88db"
THREADS = ["OMP_NUM_THREADS=1", "MKL_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1"]
NAMESPACE = ["sudo", "-n", "ip", "netns", "exec", "brawl-local-matches", "sudo", "-nu", "user", "-H"]
RUNTIME = {
    PPO / "play.py": "2d9814b5b0ff2f0d82060ec5196c81eaba2d8a0678de03bfbfb125465bd4933a",
    PPO / "collect.py": "ad72bc27b2a78a4b160338a8a3cfc878a6edb1eabc30b0ad68cbe814cbbadb4c",
    PPO / "pack.py": "6c661ce5fb3e49aba8e39f1be16a65ea867fb5581b0fab0bff62ebb0a46e7d04",
    EVALUATOR: "e4461dde41c7f7a95b1d83babbb4caaacd3b1676cb304eeeab0a09e4812c1a8a",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data) + "\n")
    tmp.replace(path)


def ensure_space():
    if shutil.disk_usage(HERE).free < 26 * 2**30:
        raise RuntimeError("halt before the 25 GiB arena floor")


def exchange(root, n, action, method="GET", data=None):
    url = (HERE / ".url").read_text().strip()
    if not url.startswith("https://") or not url.endswith(".modal.run"):
        raise ValueError("unexpected Modal endpoint")
    headers = {"Authorization": "Bearer " + (root / ".key").read_text().strip()}
    if data is not None:
        headers["X-Sha256"] = hashlib.sha256(data).hexdigest()
    req = request.Request(f"{url}/{root.name}/{n}/{action}", data=data, headers=headers, method=method)
    for attempt in range(7):
        try:
            with request.urlopen(req, timeout=250) as response:
                body = response.read()
            return body if action == "weights" else json.loads(body)
        except error.HTTPError as exc:
            if exc.code not in (408, 429, 500, 502, 503, 504):
                raise RuntimeError(f"{action}: {exc.code} {exc.read(400)!r}") from exc
        except (OSError, error.URLError):
            pass
        time.sleep(min(30, 2**attempt))
    raise RuntimeError(f"transfer failed for {action}")


def preflight(root, plan):
    ensure_space()
    for path, digest in RUNTIME.items():
        if sha(path) != digest:
            raise ValueError(f"unverified runtime {path}")
    info = exchange(root, 0, "check")
    if (info["plan"] != sha(root / "study.json") or info["parent"] != plan["parent_sha256"]
            or info["parent"] != sha(root / "parent.pt") or root.name != plan["arm"]):
        raise ValueError("remote or local control differs")
    for name in ("collect.py", "tick-inputs-enabled.json", "tick-inputs-v1", "active-entities-enabled.json",
                 "spectator.lock", "extension.json", "through-1024.json", "through-2048.json", "through-4096.json"):
        target = root / "study.json" if name.startswith(("extension", "through")) else PPO / name
        link = root / name
        if not link.is_symlink():
            link.symlink_to(target)
        if link.resolve(strict=True) != target.resolve(strict=True):
            raise ValueError(f"wrong runtime link {link}")
    steam = subprocess.check_output(["pgrep", "-ix", "steam.exe"], text=True).strip()
    if subprocess.check_output(["sudo", "-n", "ip", "netns", "identify", steam], text=True).strip() != "brawl-local-matches":
        raise RuntimeError("Steam outside offline namespace")
    if b"-offline" not in Path(f"/proc/{steam}/cmdline").read_bytes().lower():
        raise RuntimeError("Steam offline flag absent")
    print("preflight", root.name, info, "free GiB", round(shutil.disk_usage(HERE).free / 2**30, 2), flush=True)


def limit_games(root, n, action):
    """Only the isolated game child uses this PATH, never Steam, packing or the controller."""
    if action == "pack":
        return
    if not os.access(LAUNCHER, os.X_OK) or sha(LAUNCHER) != LAUNCHER_SHA:
        raise RuntimeError("missing or modified game launcher")
    # Six simultaneous games tripped the memory guard on both workers.
    # Queue launches without changing the training or evaluation schedules.
    os.environ["BRAWL_GAME_LIMIT"] = "4"
    os.environ["BRAWL_WATCH_TRAIN_BOOT"] = "1" if action == "train" else "0"
    os.environ["PATH"] = str(LAUNCHER.parent) + os.pathsep + os.environ["PATH"]


def batch(root, plan, n, action):
    sys.path[:0] = [str(PPO), str(BASE / "same-day-evaluator")]
    if action == "pack":
        import brawl_lab
        brawl_lab.__path__.insert(0, str(PPO / "modules"))
        folder = root / f"train-{n:02d}"
        if read(folder / "schedule.json") != plan["train_rounds"][n-1]:
            raise ValueError("wrong training schedule")
        prior = root / f"round-{n-1:02d}"
        cp = root/"parent.pt" if n == 1 else prior/"policy.pt"
        expected = plan["parent_sha256"] if n == 1 else read(prior/"complete.json")["checkpoint_sha256"]
        runpy.run_path(str(PPO / "pack.py"))["export"](
            folder, source=cp, parent_sha=expected, schedule_file=folder / "schedule.json",
            reserved_file=PPO / "reserved-seeds.json", expected_games=8)
        return
    if (subprocess.check_output(["ip", "route"]).strip() or subprocess.check_output(["ip", "-6", "route", "show", "default"]).strip()
            or subprocess.check_output(["ip", "-o", "link"]).count(b"\n") != 1):
        raise RuntimeError("offline game namespace required")
    limit_games(root, n, action)
    if action == "train":
        import play
        # Redirect only the writable run directory. Use the original inference switches and runner.
        play.ROOT, play.PILOT = root, plan
        with (PPO / "spectator.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            play.batch("train", n)
    else:
        release = root / f"round-{n:02d}"
        rec = read(release / "complete.json")
        approved = plan["evaluation"]
        if action.startswith("final-"):
            i = int(action.split("-")[1]) - 1
            approved = plan["final"][70*i:70*(i+1)]
        runpy.run_path(str(EVALUATOR))["play_fixtures"](
            release / action / "games", approved, f"{root.name}-{n}-{action}", str(release / "policy.pt"),
            rec["checkpoint_step"], rec["checkpoint_sha256"])


def invoke(root, n, action):
    ensure_space()
    prefix = NAMESPACE if action != "pack" else []
    subprocess.run([*prefix, "env", *THREADS, sys.executable, __file__, root.name, action, str(n)], check=True)


def archive(root, n, action, work):
    # Do not follow the arena's links to installed apps or private assets.
    path = work.with_suffix(".tar")
    if not path.exists():
        tmp = path.with_suffix(".part")
        with tarfile.open(tmp, "w") as tar:
            for p in sorted(work.rglob("*")):
                if not p.is_symlink() and p.is_file():
                    tar.add(p, arcname=p.relative_to(work), recursive=False)
        tmp.replace(path)
    receipt = exchange(root, n, action, "PUT", path.read_bytes())
    if sha(path) != receipt["sha256"]:
        raise ValueError("archive was not verified")
    return receipt["sha256"]


def train(root, plan, n):
    release = root / f"round-{n:02d}"
    release.mkdir(exist_ok=True)
    work = root / f"train-{n:02d}"
    marker = release / "complete.json"
    if not marker.exists():
        if not list(work.glob("diagnostics/*/result.json")):
            invoke(root, n, "train")
        manifest = work / "rollouts/manifest.json"
        if not manifest.exists():
            invoke(root, n, "pack")
        digest = archive(root, n, "train", work)
        write(root / "status.json", {"round": n, "stage": "updating", "time": time.time()})
        exchange(root, n, "submit", "POST", b"")
        for _ in range(150):
            receipt = exchange(root, n, "status")
            if "checkpoint_sha256" in receipt:
                break
            time.sleep(10)
        else:
            raise RuntimeError("Modal update did not finish")
        if (receipt["round"] != n or receipt["arm"] != root.name or receipt["games"] != 8
                or receipt["archive_sha256"] != digest or receipt["manifest_sha256"] != sha(manifest)
                or receipt["parent_sha256"] != read(manifest)["behavior_sha256"]):
            raise ValueError("receipt mismatch")
        tmp = release / "policy.part"
        tmp.write_bytes(exchange(root, n, "weights"))
        if sha(tmp) != receipt["checkpoint_sha256"]:
            raise ValueError("checkpoint mismatch")
        tmp.replace(release / "policy.pt")
        write(marker, receipt)
    info = read(marker)
    if sha(release / "policy.pt") != info["checkpoint_sha256"]:
        raise ValueError("local checkpoint differs")
    # Only rotate new scratch data once both the remote archive and the next policy are confirmed.
    if work.exists():
        shutil.rmtree(work)
    work.with_suffix(".tar").unlink(missing_ok=True)
    if n > 2 and (n-2)*8 not in plan["evaluation_after_games"]:
        (root / f"round-{n-2:02d}/policy.pt").unlink(missing_ok=True)
    return release


def evaluate(root, n, release, action):
    marker = release / (action + ".json")
    work = release / action
    if not marker.exists():
        if not (work / "games/complete.json").exists():
            invoke(root, n, action)
        rows = [row for p in sorted(work.glob("games/final-*/diagnostics/rolling/result.json"))
                for row in read(p)["matches"]]
        info = read(work / "games/complete.json")
        if (len(rows) != 70 or info["games"] != 70
                or info["checkpoint_sha256"] != read(release/"complete.json")["checkpoint_sha256"]):
            raise ValueError("evaluation incomplete or checkpoint changed")
        digest = archive(root, n, action, work)
        write(marker, dict(**info, archive_sha256=digest, matches=rows))
    if work.exists():
        shutil.rmtree(work)
    work.with_suffix(".tar").unlink(missing_ok=True)


def run(root, plan):
    preflight(root, plan)
    for n in range(1, len(plan["train_rounds"]) + 1):
        completed = root / f"round-{n:02d}/finished.json"
        if completed.exists():
            continue
        write(root / "status.json", {"round": n, "stage": "collecting", "time": time.time()})
        release = train(root, plan, n)
        if n*8 in plan["evaluation_after_games"]:
            actions = ["dev"]
            if n*8 in plan["final_after_games"]:
                actions.extend(f"final-{i:02d}" for i in range(1, 11))
            for action in actions:
                write(root / "status.json", {"round": n, "stage": action, "time": time.time()})
                evaluate(root, n, release, action)
        write(completed, {"games": n*8, "time": time.time()})
    write(root / "status.json", {"stage": "complete", "games": plan["training_games"], "time": time.time()})
    (root / "finished").touch()


if __name__ == "__main__":
    arm, action, *args = sys.argv[1:]
    if arm not in ("A", "B"):
        raise ValueError(arm)
    root = HERE / arm
    plan = read(root / "study.json")
    if action == "run":
        with (root / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(root, plan)
    elif action == "check":
        preflight(root, plan)
    else:
        batch(root, plan, int(args[0]), action)
