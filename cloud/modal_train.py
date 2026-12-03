"""Train the state policy on Modal GPUs. Only recorded state files go to Modal; the game never leaves the Mac.

The volume brawl-lab-state holds the converted matches (/collector), packed data (/packed/NAME) and runs
(/runs/NAME). Curves go to W&B (Modal secret "wandb": WANDB_API_KEY and WANDB_BASE_URL, project brawl-lab);
checkpoints stay on the volume until downloaded. Training holds the packed splits in GPU memory (--gpu-data).

  modal volume put brawl-lab-state data/state/collector-manifest.json /collector-manifest.json      # once
  modal volume put brawl-lab-state data/state/collector /collector                                    # once, 5.6 GB
  modal run cloud/modal_train.py --action pack --packed v3                     # CPU only: pack inputs v3
  modal run cloud/modal_train.py --name NAME --packed v3 --gpu H100 --extra "--steps 50000 --width 512 --layers 8"
  modal volume get brawl-lab-state /runs/NAME runs/modal/                      # checkpoints and metrics
"""
import shlex
import subprocess
import sys

import modal

app = modal.App("brawl-lab-train")
volume = modal.Volume.from_name("brawl-lab-state", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch", "numpy", "wandb==0.31.0")
         .add_local_python_source("brawl_lab"))


@app.function(image=image, volumes={"/vol": volume}, cpu=8, memory=16384, timeout=4 * 3600)
def pack(packed: str, limit: int = 0, root: str = "/collector", manifest: str = "/collector-manifest.json",
         inputs: str = "v3"):
    cmd = [sys.executable, "-m", "brawl_lab.state_pack", f"/vol{manifest}", f"/vol/packed/{packed}",
           "--inputs", inputs, "--root", f"/vol{root}"]
    if limit:
        cmd += ["--limit", str(limit)]
    subprocess.run(cmd, check=True)
    volume.commit()


@app.function(image=image, volumes={"/vol": volume}, secrets=[modal.Secret.from_name("wandb")], gpu="H100",
              cpu=8, memory=32768, timeout=12 * 3600)
def train(name: str, packed: str, extra: str):
    """packed: a packed dataset name on the volume, or npz:<manifest>:<root>:<inputs> to build inputs straight from
    converted matches into GPU memory (no packed file)."""
    import torch
    print(torch.cuda.get_device_name(0), flush=True)
    if packed.startswith("npz:"):
        _, manifest, root, inputs = packed.split(":")
        if root.endswith(".tar"):  # one archive: a single fast read, then local disk (thousands of small volume reads are slow)
            import time
            start = time.time()
            subprocess.run(["mkdir", "-p", "/tmp/data"], check=True)
            subprocess.run(["tar", "-xf", f"/vol{root}", "-C", "/tmp/data"], check=True)
            root_path = "/tmp/data/" + root.rsplit("/", 1)[-1][:-len(".tar")]
            print(f"extracted {root} in {time.time() - start:.0f} s", flush=True)
        else:
            root_path = f"/vol{root}"
        source = ["--npz-manifest", f"/vol{manifest}", "--npz-root", root_path, "--inputs", inputs, "--workers", "8"]
    else:
        source = ["--packed", f"/vol/packed/{packed}", "--gpu-data"]
    cmd = [sys.executable, "-m", "brawl_lab.state_policy", *source, "--out", f"/vol/runs/{name}",
           "--device", "cuda", "--wandb-project", "brawl-lab", *shlex.split(extra)]
    try:
        subprocess.run(cmd, check=True)
    finally:
        volume.commit()


@app.local_entrypoint()
def main(action: str = "train", name: str = "", packed: str = "v3", gpu: str = "H100", extra: str = "", limit: int = 0,
         root: str = "/collector", manifest: str = "/collector-manifest.json", inputs: str = "v3"):
    if action == "pack":
        pack.remote(packed, limit, root, manifest, inputs)
    else:
        if not name:
            raise SystemExit("--name is required")
        train.with_options(gpu=gpu).remote(name, packed, extra)
