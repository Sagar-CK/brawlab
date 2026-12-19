"""One private, resumable training queue for the two unanchored PPO policies."""
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import tarfile
import tempfile
import time

import modal

NAME = "brawl-ppo-controls-20261216"
app = modal.App(NAME)
store = modal.Volume.from_name(NAME)
ROOT = Path("/study")
PLAN = {"A": "2f14bd22e45c51f6d07a97442cf899f6d5adc81d5a83ac2db49c0e7218400e35",
        "B": "7507418074476adc3ff40e18cfa8359c0bd7d0ac4cf604c65b22f2e9287a5f27"}
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.14.1", "numpy==2.4.6")
         .add_local_python_source("brawl_lab"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data) + "\n")
    tmp.replace(path)


def plan_for(arm):
    path = ROOT / arm / "study.json"
    if sha(path) != PLAN[arm]:
        raise ValueError("control design changed")
    return read(path)


def budget():
    # A single serialized GPU worker bounds charges while account metering catches up.
    start = float(os.environ["PPO_METER_START"])
    limit = float(os.environ["PPO_LIMIT"])
    if not (math.isfinite(start) and start >= 0 and math.isfinite(limit) and limit > 0):
        raise ValueError("Invalid spending guard")
    summary = modal.Workspace.from_context().billing.summary()
    metered, billed = float(summary.metered_cost), float(summary.billed_cost)
    if not (time.strftime("%Y-%m", time.gmtime()) == os.environ["PPO_BILLING_MONTH"] and
            start <= metered < start + limit and billed < limit):
        raise RuntimeError("Paused at the shared Modal spending guard or billing period boundary")
    return dict(metered=metered, billed=billed)


def unpack(archive, folder):
    expected = {"manifest.json", *(f"game-{i:02d}.npz" for i in range(8))}
    with tarfile.open(archive, "r:") as batch:
        for item in batch:
            if not item.name.startswith("rollouts/"):
                continue
            name = item.name.removeprefix("rollouts/")
            if name not in expected or not item.isfile() or not 0 < item.size < 16_000_000:
                raise ValueError("invalid rollout member")
            expected.remove(name)
            (folder / name).write_bytes(batch.extractfile(item).read())
    if expected:
        raise ValueError("incomplete training batch")
    rows = read(folder / "manifest.json")["games"]
    if sorted(row["file"] for row in rows) != [f"game-{i:02d}.npz" for i in range(8)]:
        raise ValueError("unexpected rollout filenames")


@app.function(image=image, volumes={"/study": store}, gpu="H100", cpu=4, memory=24576,
              max_containers=1, timeout=600, scaledown_window=2, retries=0)
def update(arm, n, batch_sha, cost):
    from brawl_lab.ppo_pilot import train_round
    store.reload()
    plan = plan_for(arm)
    base = ROOT / arm
    folder = base / f"round-{n:02d}"
    marker = folder / "complete.json"
    if marker.exists():
        return read(marker)["checkpoint_sha256"]
    try:
        prior = base / f"round-{n-1:02d}"
        parent = base / "parent.pt" if n == 1 else prior / "policy.pt"
        opt = None if n == 1 else prior / "optimizer.pt"
        if n > 1:
            previous = read(prior / "complete.json")
            if sha(opt) != previous["optimizer_sha256"] or sha(parent) != previous["checkpoint_sha256"]:
                raise ValueError("invalid resume pair")
        archive = folder / "train.tar"
        if sha(archive) != batch_sha:
            raise ValueError("training archive differs")
        with tempfile.TemporaryDirectory() as tmp:
            unpack(archive, Path(tmp))
            info = train_round(plan, n, parent, None, Path(tmp), folder, opt)
        info.update(arm=arm, plan_sha256=PLAN[arm], archive_sha256=batch_sha,
                    call_id=modal.current_function_call_id(), billing_at_submit=cost)
        write(marker, info)
        store.commit()
        return info["checkpoint_sha256"]
    except Exception as exc:
        write(folder / "failure.json", {"error": repr(exc), "call_id": modal.current_function_call_id()})
        store.commit()
        raise


def receive(env, path, limit):
    size = int(env.get("CONTENT_LENGTH") or 0)
    expected = env.get("HTTP_X_SHA256", "")
    if not 0 < size <= limit or not re.fullmatch("[0-9a-f]{64}", expected):
        raise ValueError("invalid archive size or checksum")
    if not path.exists():
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as out:
            while size:
                chunk = env["wsgi.input"].read(min(size, 2**20))
                if not chunk:
                    raise ValueError("short transfer")
                out.write(chunk)
                size -= len(chunk)
        if sha(tmp) != expected:
            raise ValueError("archive checksum mismatch")
        tmp.replace(path)
        store.commit()
        store.reload()
    if sha(path) != expected:
        raise ValueError("immutable archive differs")
    return {"sha256": expected}


@app.function(image=modal.Image.debian_slim(python_version="3.12"), volumes={"/study": store},
              cpu=.5, memory=1536, max_containers=1, timeout=240, scaledown_window=5,
              env={k: os.getenv(k, "") for k in
                   ("KEY_A", "KEY_B", "PPO_BILLING_MONTH", "PPO_METER_START", "PPO_LIMIT")})
@modal.wsgi_app()
def exchange():
    def serve(env, start):
        def answer(status, obj):
            data = json.dumps(obj).encode()
            start(status, [("Content-Type", "application/json"), ("Content-Length", str(len(data)))])
            return [data]

        match = re.fullmatch(r"/([AB])/([0-9]{1,4})/([a-z0-9-]+)", env["PATH_INFO"])
        if not match:
            return answer("404 Not Found", {})
        arm, number, action = match.groups()
        key = env.get("HTTP_AUTHORIZATION", "").removeprefix("Bearer ")
        if not key or not hmac.compare_digest(hashlib.sha256(key.encode()).hexdigest(), os.environ["KEY_"+arm]):
            return answer("403 Forbidden", {})
        method = env["REQUEST_METHOD"]
        n = int(number)
        store.reload()
        plan = plan_for(arm)
        base = ROOT / arm
        if n == 0 and action == "check" and method == "GET":
            return answer("200 OK", dict(plan=PLAN[arm], parent=sha(base/"parent.pt"), **budget()))
        if n == 0 and action in ("parent", "plan") and method == "GET":
            path = base / ("parent.pt" if action == "parent" else "study.json")
            start("200 OK", [("Content-Type", "application/octet-stream"),
                             ("Content-Length", str(path.stat().st_size))])
            return [path.read_bytes()]
        if n < 1 or n > len(plan["train_rounds"]):
            return answer("404 Not Found", {})
        folder = base / f"round-{n:02d}"
        marker = folder / "complete.json"
        if (folder / "failure.json").exists():
            return answer("409 Conflict", read(folder / "failure.json"))
        if method == "GET" and action == "status":
            return answer("200 OK", read(marker) if marker.exists() else {"state": "pending"})
        if method == "GET" and action == "weights" and marker.exists():
            path = folder / "policy.pt"
            start("200 OK", [("Content-Type", "application/octet-stream"),
                             ("Content-Length", str(path.stat().st_size))])
            return [path.read_bytes()]
        if n > 1 and not (base / f"round-{n-1:02d}" / "complete.json").exists():
            return answer("409 Conflict", {"error": "missing predecessor"})
        folder.mkdir(exist_ok=True)
        archive = folder / "train.tar"
        if method == "PUT" and action == "train":
            return answer("200 OK", receive(env, archive, 128 * 2**20))
        if method == "POST" and action == "submit":
            submitted = folder / "submission.json"
            if not submitted.exists() and not marker.exists():
                try:
                    cost = budget()
                except RuntimeError as e:
                    return answer("402 Payment Required", {"error": str(e)})
                batch_sha = sha(archive)
                with tempfile.TemporaryDirectory() as tmp:
                    unpack(archive, Path(tmp))
                    manifest = read(Path(tmp) / "manifest.json")
                    prev = base / f"round-{n-1:02d}"
                    parent = plan["parent_sha256"] if n == 1 else read(prev/"complete.json")["checkpoint_sha256"]
                    if manifest["behavior_sha256"] != parent or sorted(
                            (m["fixture"] for m in manifest["games"]), key=lambda r:(r["setup_id"],r["policy_slot"])
                    ) != plan["train_rounds"][n-1]:
                        return answer("409 Conflict", {"error": "wrong behavior or fixtures"})
                # A new verified batch proves the preceding policy made it to Boat.
                if n > 2 and (n-2)*8 not in plan["evaluation_after_games"]:
                    obsolete = base / f"round-{n-2:02d}"
                    for file in ("policy.pt", "optimizer.pt"):
                        (obsolete / file).unlink(missing_ok=True)
                task = update.spawn(arm, n, batch_sha, cost)
                write(submitted, dict(call=task.object_id, submitted=time.time(), cost=cost))
                store.commit()
            return answer("200 OK", {"submitted": True})
        if method == "PUT" and marker.exists() and (
                (action == "dev" and n*8 in plan["evaluation_after_games"]) or
                (re.fullmatch("final-(0[1-9]|10)", action) and n*8 in plan["final_after_games"])):
            return answer("200 OK", receive(env, folder / (action + ".tar"), 512 * 2**20))
        return answer("404 Not Found", {})
    return serve
