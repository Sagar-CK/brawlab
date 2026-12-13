"""Four-hour, seed-101 comparisons at width 256 using the frozen training recipe."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import modal

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "experiments/size-pilot-20261115"
STUDY = "history-32-20261124"
ENTITY_STUDY = "entity-32-20261124"
CONTROL = Path("/vol/runs/size-confirmation-v2-20261117/execution-02")
app = modal.App("brawl-lab-history-32")
entity_app = modal.App("brawl-lab-entity-32")
ablation_app = modal.App("brawl-lab-entity-inputs-32")
volume = modal.Volume.from_name("brawl-lab-state")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.14.1", "numpy==2.4.6").pip_install("wandb==0.31.0")
         .add_local_python_source("brawl_lab")
         .add_local_file(ROOT / "data/state/v6-assets.json", "/opt/assets.json")
         .add_local_file(ROOT / "experiments/v6-data-exclusions.json", "/opt/exclusions.json")
         .add_local_file(PILOT / "data-contract.json", "/opt/pilot/data-contract.json")
         .add_local_file(PILOT / "reserved-seeds.json", "/opt/pilot/reserved-seeds.json"))


options = dict(image=image, volumes={"/vol": volume}, secrets=[modal.Secret.from_name("wandb")],
               gpu="H100", cpu=8, memory=32768, timeout=14400, retries=0, max_containers=1)


@app.function(**options)
def train():
    return train_policy(time.monotonic(), STUDY, "pooled", "w256-s101-h32")


@entity_app.function(**options)
def train_entity():
    return train_policy(time.monotonic(), ENTITY_STUDY, "entity", "w256-s101-h32-entity")


@ablation_app.function(**{**options, "max_containers": 2})
def train_ablation(input_ablation: str):
    if input_ablation not in ("loose-weapons", "opponent-buttons"):
        raise ValueError(f"unexpected ablation {input_ablation}")
    return train_policy(time.monotonic(), f"{input_ablation}-32-20261125", "entity",
                        f"w256-s101-h32-{input_ablation}", input_ablation)


def train_policy(origin, study, variant, model_dir, input_ablation="none"):
    base = Path("/vol/runs") / study
    from brawl_lab import train_v6
    from brawl_lab.allocation_endpoints import AllocationEndpoints

    source = (CONTROL / "frozen/manifest.json").read_bytes()
    if hashlib.sha256(source).hexdigest() != "c77388ad6aed26d4eeb85c1f9f007de906dcc6b2c4bb8c34bdacb5dfdf87d632":
        raise ValueError("unexpected control manifest")
    plan = json.loads(source)
    args = list(plan["common_args"])
    history_index = args.index("--history") + 1
    if args[history_index] != "64":
        raise ValueError("expected a 64-tick control")
    args[history_index] = "32"
    args[args.index("--variant") + 1] = variant
    if input_ablation != "none":
        args += ["--input-ablation", input_ablation]
    args += ["--context-only-ticks", "63", "--width", "256", "--seed", "101",
             "--out", str(base / model_dir), "--wandb-group", study,
             "--checkpoint-seconds", "900", "1800", "3600", "5400", "10800"]
    base.mkdir(exist_ok=False)  # A second submission must never train a duplicate.
    (base / "call.json").write_text(json.dumps({"call_id": modal.current_function_call_id(),
                                                "started": time.time(), "args": args}, indent=2))
    volume.commit()
    scratch = tempfile.mkdtemp(prefix="brawl-wandb-")
    os.environ["BRAWL_LAB_WANDB_DIR"] = os.environ["WANDB_DIR"] = scratch
    clock = AllocationEndpoints(origin, [7200, 14400], 300, commit=volume.commit)
    try:
        train_v6.main(args, allocation=clock, expected_data=plan["expected_data"])
        if not clock.finished or clock.records[-1]["endpoint_seconds"] != 14400:
            raise ValueError("missing final four-hour checkpoint")
        result = clock.records[-1]
        (base / "complete.json").write_text(json.dumps(result, indent=2))
        return result
    except Exception as error:
        (base / "failure.json").write_text(repr(error))
        raise
    finally:
        volume.commit()
