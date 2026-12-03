"""Train the state policy (brawl_lab.state_policy) on a Modal GPU. Never runs the game.

Converted match files (.npz) live in a Modal Volume; runs are written back to it.

  modal volume create brawl-lab-state                       # once
  modal volume put brawl-lab-state data/state/collector state/collector   # upload converted matches
  modal run cloud/modal_state_policy.py --manifest data/state/collector-manifest.json \
      --out policy-001 --gpu L4 --extra "--steps 20000 --batch-size 1024"
  modal volume get brawl-lab-state runs/policy-001 runs/    # download metrics and checkpoint

Each run costs GPU time; choose --gpu (L4, A10G, A100, H100) per experiment.
"""
import modal

app = modal.App("brawl-lab-state-policy")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch", "numpy")
         .add_local_python_source("brawl_lab"))
volume = modal.Volume.from_name("brawl-lab-state", create_if_missing=True)


@app.function(image=image, gpu="L4", volumes={"/vol": volume}, timeout=8 * 60 * 60, memory=32768)
def fit(train_files: list[str], val_files: list[str], out_name: str, extra: list[str]):
    import subprocess
    import sys
    cmd = [sys.executable, "-m", "brawl_lab.state_policy",
           "--train", *[f"/vol/{f}" for f in train_files],
           "--val", *[f"/vol/{f}" for f in val_files],
           "--out", f"/vol/runs/{out_name}", "--device", "cuda", *extra]
    subprocess.run(cmd, check=True)
    volume.commit()


@app.local_entrypoint()
def main(out: str, train: str = "", val: str = "", manifest: str = "", prefix: str = "state/collector",
         gpu: str = "L4", extra: str = ""):
    """Give --train/--val as volume paths, or --manifest (a local state_manifest file) whose files were
    uploaded under --prefix in the volume."""
    if manifest:
        import json
        import os
        files = json.load(open(manifest))["summary"]["files"]
        train_files = [f"{prefix}/{os.path.basename(f)}" for f in files["train"]]
        val_files = [f"{prefix}/{os.path.basename(f)}" for f in files["val"]]
    else:
        train_files, val_files = train.split(","), val.split(",")
    fit.with_options(gpu=gpu).remote(train_files, val_files, out, extra.split())
    print(f"Done. Download with: modal volume get brawl-lab-state runs/{out} runs/")
