"""Run the single matched v6 integration update on Modal."""
import json
from pathlib import Path

import modal

from cloud.short_history import image, volume

app = modal.App("brawl-lab-ppo-smoke")
BASE = Path("/vol/runs/ppo-smoke-20261128")
PARENT = Path("/vol/runs/entity-32-20261124")
SHA = "b23cb18ea5281dbc80f32ed99eca93cdd31e29408645d51f7d99ecafdc15d9c9"


@app.function(image=image, volumes={"/vol": volume}, gpu="H100", cpu=4, memory=16384,
              max_containers=1, timeout=900, retries=0)
def train_once(manifest_sha: str):
    from brawl_lab.ppo_v6 import digest, update
    volume.reload()
    seal = json.loads((PARENT / "complete.json").read_bytes())
    if seal["sha256"] != SHA or digest(BASE / "rollouts/manifest.json") != manifest_sha:
        raise ValueError("the parent or the two rollout games changed")
    output = BASE / "update-01"
    marker = output / "complete.json"
    if marker.exists():
        result = json.loads(marker.read_bytes())
        if result["manifest_sha256"] != manifest_sha or digest(output / "policy.pt") != result["checkpoint_sha256"]:
            raise ValueError("inconsistent previous update")
        return result
    parent = PARENT / "w256-s101-h32-entity" / seal["checkpoint"]
    if digest(parent) != SHA:
        raise ValueError("Modal parent weights differ from the verified Boat parent")
    result = update(parent, BASE / "rollouts", output, device="cuda")
    if result["parent_sha256"] != SHA:
        raise ValueError("unexpected updated parent")
    tmp = marker.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(marker)
    volume.commit()
    return result
