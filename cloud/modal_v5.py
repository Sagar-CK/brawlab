"""Train policy v5 (brawl_lab.train_v5) on Modal GPUs. Only recorded state goes to Modal; the game never leaves the Mac.

Data: the collector-3 matches as tar shards with byte indexes on the volume brawl-lab-state under /v3
(brawl_lab.state_shards; 36 train, 2 val, 2 test shards of about 2,000 matches each), plus /v3/vocab.json. Runs are
written to /runs/NAME on the same volume (checkpoints, metrics.json); curves go to W&B (Modal secret "wandb", project
brawl-lab, group v5).

  python -m brawl_lab.state_shards data/state/collector-v3-manifest.json /tmp/v3-shards \
      --root data/state/collector-v3 --upload brawl-lab-state:/v3            # once, about 5.5 h at 3 MB/s
  modal run cloud/modal_v5.py --action smoke                                  # about 15 min of H100: see smoke()
  modal run --detach cloud/modal_v5.py --name v5-512x8 --extra "--width 512 --layers 8 --steps 50000"
  modal volume get brawl-lab-state /runs/v5-512x8 runs/modal/
  modal run cloud/modal_v5.py --name v5-512x8-dagger-r1 --timeout-minutes 60 \
      --extra "--init /vol/runs/v5-512x8/policy-best.pt --extra-manifest /vol/dagger/r1/manifest.json --steps 2000"
"""
import json
import shlex
import subprocess
import sys
import threading
import time

import modal

app = modal.App("brawl-lab-v5")
volume = modal.Volume.from_name("brawl-lab-state", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch", "numpy", "wandb==0.31.0")
         .add_local_python_source("brawl_lab"))
SHARDS = "/vol/v3"


def _commit_every(seconds, stop):
    """Commit the volume now and then, so checkpoints of a long run are visible (and kept) before it ends."""
    while not stop.wait(seconds):
        try:
            volume.commit()
        except Exception as error:  # a failed background commit must not stop training
            print(f"background commit failed: {error!r}", flush=True)


def _run(name, extra, workers):
    cmd = [sys.executable, "-m", "brawl_lab.train_v5", "--shards", SHARDS, "--out", f"/vol/runs/{name}",
           "--device", "cuda", "--workers", str(workers), *shlex.split(extra)]
    print(" ".join(cmd), flush=True)
    return subprocess.run(cmd, check=True)


@app.function(image=image, volumes={"/vol": volume}, secrets=[modal.Secret.from_name("wandb")], gpu="H100",
              cpu=8, memory=32768, timeout=24 * 3600)
def train(name: str, extra: str, workers: int = 6):
    import torch
    print(torch.cuda.get_device_name(0), torch.__version__, flush=True)
    stop = threading.Event()
    threading.Thread(target=_commit_every, args=(600, stop), daemon=True).start()
    try:
        _run(name, f"--resume --wandb-project brawl-lab --wandb-group v5 {extra}", workers)
    finally:
        stop.set()
        volume.commit()


@app.function(image=image, volumes={"/vol": volume}, gpu="H100", cpu=8, memory=32768, timeout=2 * 3600)
def smoke(name: str, sizes: str, steps: int, workers: int = 6):
    """1) A short real run (512x8): loss must fall, evaluation, checkpoints and the cached-step check must work on the
    GPU. 2) Training speed per model size (no W&B), for the sweep's cost estimate. Uses whatever shards are uploaded."""
    import torch
    print(torch.cuda.get_device_name(0), torch.__version__, flush=True)
    report = {}
    try:
        _run(f"{name}/run", f"--width 512 --layers 8 --steps {steps} --eval-every {steps // 2} --ckpt-every {steps} "
                            "--val-matches 64 --warmup 100 --cache-test", workers)
        report["run"] = json.load(open(f"/vol/runs/{name}/run/metrics.json"))
        for size in sizes.split(","):
            width, layers = (int(v) for v in size.split("x"))
            for compiled in (False, True):
                tag = f"{size}{'-compiled' if compiled else ''}"
                out = f"/tmp/speed-{tag}"  # speed runs keep nothing
                cmd = (f"--width {width} --layers {layers} --steps 120 --log-every 40 --eval-every 1000000 "
                       f"--ckpt-every 1000000 --val-matches 2 --val-per-match 1 --warmup 10"
                       + (" --compile" if compiled else ""))
                started = time.time()
                try:
                    lines = subprocess.run([sys.executable, "-m", "brawl_lab.train_v5", "--shards", SHARDS, "--out", out,
                                            "--device", "cuda", "--workers", str(workers), *shlex.split(cmd)],
                                           check=True, capture_output=True, text=True).stdout.splitlines()
                except subprocess.CalledProcessError as error:
                    report[tag] = {"error": error.stderr[-2000:]}
                    print(json.dumps({tag: report[tag]}), flush=True)
                    continue
                logs = [json.loads(x) for x in lines if x.startswith("{")]
                last = [x for x in logs if "train/tokens_per_second" in x][-1]
                report[tag] = {"params": logs[0]["params"], "embedding_params": logs[0]["embedding_params"],
                               "tokens_per_second": last["train/tokens_per_second"],
                               "data_wait_share": last["train/data_wait_share"],
                               "gpu_peak_gb": last.get("train/gpu_peak_gb"), "wall_seconds": round(time.time() - started)}
                print(json.dumps({tag: report[tag]}), flush=True)
    finally:
        with open(f"/vol/runs/{name}/smoke.json", "w") as f:
            json.dump(report, f, indent=1)
        volume.commit()
    return report


@app.local_entrypoint()
def main(action: str = "train", name: str = "", extra: str = "", gpu: str = "H100", workers: int = 6,
         sizes: str = "384x6,512x8,768x12,1024x16", steps: int = 600, timeout_minutes: int = 0):
    if action == "smoke":
        report = smoke.remote(name or f"v5-smoke-{time.strftime('%m%d-%H%M')}", sizes, steps, workers)
        print(json.dumps({k: (v if k != "run" else {"best": v.get("best"), "cache_test": v.get("cache_test")})
                          for k, v in report.items()}, indent=1))
    else:
        if not name:
            raise SystemExit("--name is required")
        # --timeout-minutes: a hard stop for short runs (fine-tunes), so a stuck run can't keep a GPU for 24 h
        options = {"gpu": gpu, **({"timeout": timeout_minutes * 60} if timeout_minutes else {})}
        train.with_options(**options).remote(name, extra, workers)
