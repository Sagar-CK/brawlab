"""Continue the sealed four-hour policy on its original data stream and optimizer."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import modal

from cloud.short_history import options, volume

app = modal.App("brawl-lab-imitation-8h")
STUDY = "imitation-8h-20261125"
MODEL_DIR = "w256-h32-entity-s101"
PARENT = Path("/vol/runs/entity-32-20261124")
PARENT_MODEL = PARENT / "w256-s101-h32-entity"
SOURCE_SHA = "fe507019fc41ea3b61322ba6c764a48bbf48f89edeb974cf3f59402fc74f0ab9"
POLICY_SHA = "b23cb18ea5281dbc80f32ed99eca93cdd31e29408645d51f7d99ecafdc15d9c9"
PARENT_STEP = 54573


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def digest(sources):
    return hashlib.sha256(json.dumps(sources, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def restore(out):
    import brawl_lab
    import torch

    seal = read(PARENT / "complete.json")
    assert (seal["endpoint_seconds"], seal["step"], seal["sha256"]) == (14400, PARENT_STEP, POLICY_SHA)
    with (PARENT_MODEL / seal["checkpoint"]).open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == POLICY_SHA
    archived = {p.name: p.read_text() for p in (PARENT_MODEL / "source").glob("*.py")}
    if digest(archived) != SOURCE_SHA:
        raise ValueError("Parent training implementation differs from the frozen baseline")
    # Permit the existing absolute allocation timer on a verified resume. Keep the
    # archived network, optimizer, sample generator, trainer loop and clock intact.
    source = Path(tempfile.mkdtemp(prefix="imitation-source-"))
    resumed = archived.copy()
    guard = "if allocation and (a.init or a.resume or a.max_seconds or a.stop_after_step):"
    assert archived["train_v6.py"].count(guard) == 1
    resumed["train_v6.py"] = archived["train_v6.py"].replace(guard, guard.replace(" or a.resume", ""))
    for name, content in resumed.items():
        (source / name).write_text(content)
    brawl_lab.__path__.insert(0, str(source))

    state = torch.load(PARENT_MODEL / "last.pt", map_location="cpu", mmap=True, weights_only=False)
    weights = torch.load(PARENT_MODEL / seal["checkpoint"], map_location="cpu", mmap=True, weights_only=False)
    assert state["step"] == weights["step"] == PARENT_STEP
    assert state["targets_seen"] == weights["targets_seen"] == seal["targets_seen"]
    assert state["model"].keys() == weights["model"].keys()
    assert all(torch.equal(w, weights["model"][k]) for k, w in state["model"].items())
    assert state["data"] == read(PARENT_MODEL / "config.json")["data"]
    assert state["data"]["implementation_sha256"] == SOURCE_SHA
    assert state["sched"]["last_epoch"] == PARENT_STEP and state["optim"]["state"]
    assert state["rng"] is not None and state["cuda_rng"] is not None
    assert state["args"]["seed"] == 101 and state["config"] == weights["config"]
    assert (state["config"]["variant"], state["config"]["width"], state["config"]["history"],
            state["config"].get("input_ablation", "none")) == ("entity", 256, 32, "none")
    record = dict(parent_policy_sha256=POLICY_SHA, parent_step=PARENT_STEP,
                  parent_targets=state["targets_seen"], parent_source_sha256=SOURCE_SHA,
                  continuation_source_sha256=digest(resumed), parent_wandb_id=state["wandb_id"])
    # Only bookkeeping on this copy changes: completed save times, run
    # identity, and the source receipt for the one-line timer guard above.
    state["args"]["checkpoint_seconds"] = []
    state["wandb_id"] = None
    state["data"]["implementation_sha256"] = record["continuation_source_sha256"]
    state.setdefault("resume_migrations", []).append(record)
    torch.save(state, out / "last.pt")
    write(out.parent / "resume.json", record)


@app.function(**options)
def train():
    start = time.monotonic()
    root = Path("/vol/runs") / STUDY
    root.mkdir(exist_ok=False)
    out = root / MODEL_DIR
    out.mkdir()
    call_id = modal.current_function_call_id()
    args = list(read(PARENT / "call.json")["args"])
    flags = args.index("--checkpoint-seconds")
    assert args[flags + 1:] == ["900", "1800", "3600", "5400", "10800"]
    args = args[:flags] + ["--resume"]
    args[args.index("--out") + 1] = str(out)
    args[args.index("--wandb-group") + 1] = STUDY
    write(root / "call.json", dict(call_id=call_id, started=time.time(), args=args))
    volume.commit()
    try:
        restore(out)
        from brawl_lab import train_v6
        from brawl_lab.allocation_endpoints import AllocationEndpoints

        expected = read(PARENT_MODEL / "config.json")["data"].copy()
        expected.pop("implementation_sha256")
        scratch = tempfile.mkdtemp(prefix="imitation-wandb-")
        os.environ["WANDB_DIR"] = os.environ["BRAWL_LAB_WANDB_DIR"] = scratch

        def publish():
            record = read(out / "allocation-endpoints.json")[-1]
            seconds = record["endpoint_seconds"]
            assert seconds in (7200, 14400) and record["step"] > PARENT_STEP
            total = 14400 + seconds
            write(root / f"release-{total // 3600}h.json", dict(
                record, endpoint_seconds=total, segment_endpoint_seconds=seconds,
                parent_policy_sha256=POLICY_SHA, call_id=call_id))
            volume.commit()

        clock = AllocationEndpoints(start, [7200, 14400], 300, commit=publish)
        train_v6.main(args, allocation=clock, expected_data=expected)
        assert clock.finished and (root / "release-8h.json").is_file()
        final = read(root / "release-8h.json")
        write(root / "complete.json", final)
        return final
    except Exception as error:
        write(root / "failure.json", {"error": repr(error)})
        raise
    finally:
        volume.commit()
