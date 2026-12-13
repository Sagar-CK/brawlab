"""Run the five remaining confirmation arms in separate, single-use GPU containers."""
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import modal

STUDY = "size-confirmation-v2-20261117"
ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "experiments" / STUDY
PILOT = ROOT / "experiments/size-pilot-20261115"
BASE = Path("/vol/runs") / STUDY / "execution-03"
app = modal.App("brawl-lab-size-confirmation-v2")
volume = modal.Volume.from_name("brawl-lab-state")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.14.1", "numpy==2.4.6").pip_install("wandb==0.31.0")
         .add_local_python_source("brawl_lab")
         .add_local_file(ROOT / "data/state/v6-assets.json", "/opt/assets.json")
         .add_local_file(ROOT / "experiments/v6-data-exclusions.json", "/opt/exclusions.json")
         .add_local_file(PILOT / "data-contract.json", "/opt/pilot/data-contract.json")
         .add_local_file(PILOT / "reserved-seeds.json", "/opt/pilot/reserved-seeds.json")
         .add_local_dir(SPEC, "/opt/confirmation"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def store(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(tmp, path)


@app.function(image=image, volumes={"/vol": volume}, secrets=[modal.Secret.from_name("wandb")],
              gpu="H100", cpu=8, memory=32768, timeout=14400, retries=0,
              max_containers=5, single_use_containers=True)
def train(name: str, recovery_hash: str):
    origin = time.monotonic()
    start_utc = time.time()
    amendment = Path("/opt/confirmation/parallel-recovery.json")
    original = Path("/opt/confirmation/manifest.json")
    if sha(amendment) != recovery_hash:
        raise ValueError("parallel execution specification changed")
    recovery = json.loads(amendment.read_text())
    if sha(original) != recovery["study_sha256"] or name not in recovery["remaining"]:
        raise ValueError("run is outside the approved remaining arms")
    plan = json.loads(original.read_text())
    # Single-use containers mount a fresh volume snapshot at startup. All reservations
    # are committed before dispatch, and sibling workers only write their own files.
    if any((path / "STOP").exists() for path in (BASE, BASE.parent, Path(plan["remote_output"]))):
        raise RuntimeError("manual study stop")
    reserved = json.loads((BASE / "reservation.json").read_text())
    if reserved["recovery_sha256"] != recovery_hash or name not in reserved["names"]:
        raise RuntimeError("missing budget reservation")
    spec = next(r for r in plan["runs"] if r["name"] == name)
    scratch = tempfile.mkdtemp(prefix="brawl-wandb-")
    os.environ["BRAWL_LAB_WANDB_DIR"] = os.environ["WANDB_DIR"] = scratch
    out = BASE / name
    claim = BASE / f"started-{name}.json"
    with claim.open("x") as f:
        json.dump(dict(name=name, entered_at=start_utc, recovery_sha256=recovery_hash,
                       call_id=modal.current_function_call_id(), wandb_scratch=scratch), f)
    volume.commit()
    from brawl_lab import train_v6, state_v6
    from brawl_lab.allocation_endpoints import AllocationEndpoints
    sources = {**plan["training_source_sha256"], "v6_tracking.py": recovery["tracker_sha256"]}
    for rel, expected in sources.items():
        if sha(Path(train_v6.__file__).parent / rel) != expected:
            raise ValueError(f"training source changed: {rel}")
    if sha("/opt/confirmation/validation-windows.json") != plan["validation_windows_sha256"]:
        raise ValueError("validation descriptors changed")
    clock = AllocationEndpoints(origin, spec["endpoints"], spec["save_allowance"], commit=volume.commit)
    args = [*plan["common_args"], "--out", str(out), "--width", str(spec["width"]),
            "--seed", str(spec["seed"]), "--wandb-group", STUDY]
    args += ["--checkpoint-seconds", "900", "1800", "3600", "5400", "10800"]
    try:
        train_v6.main(args, allocation=clock, expected_data=plan["expected_data"])
        records = json.loads((out / "allocation-endpoints.json").read_text())
        if [r["endpoint_seconds"] for r in records] != spec["endpoints"] or not clock.finished:
            raise RuntimeError("missing allocation endpoints")
        if len({r["step"] for r in records}) != len(records):
            raise RuntimeError("duplicate endpoint weights")
        import torch
        for r in records:
            path = out / r["checkpoint"]
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            if (sha(path) != r["sha256"] or ckpt["step"] != r["step"] or
                    ckpt["targets_seen"] != r["targets_seen"] or ckpt["input_precision"] != state_v6.INPUT_PRECISION or
                    ckpt["args"]["seed"] != spec["seed"] or ckpt["config"]["width"] != spec["width"]):
                raise RuntimeError("saved checkpoint identity mismatch")
            del ckpt
        result = dict(name=name, state="complete", endpoints=records, entered_at=start_utc,
                      allocation_seconds=clock.elapsed(), tracking=json.loads((out/"wandb-run.json").read_text()))
        if result["allocation_seconds"] >= spec["endpoints"][-1]:
            raise TimeoutError("post-checks exceeded allocation")
        store(BASE / f"result-{name}.json", result)
        volume.commit()
        return result
    except Exception as error:
        store(BASE / f"failure-{name}.json", dict(error=repr(error), elapsed=clock.elapsed()))
        volume.commit()
        raise
