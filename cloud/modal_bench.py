"""Speed of one state-policy training step on Modal GPUs, using random tensors: nothing from the game is uploaded.

Same model code and step as brawl_lab.state_policy (bf16 autocast, loss at every position, AdamW). Runs L4,
A100-80GB and H100 in parallel and writes runs/modal-bench.json. Costs well under $1.
  modal run cloud/modal_bench.py
  python cloud/modal_bench.py --local          # the same benchmark on this Mac's GPU (MPS)
"""
import json
import sys
import time
from pathlib import Path

try:
    import modal
except ImportError:  # --local runs in the project environment, which does not include Modal
    modal = None

CONFIGS = [(256, 4), (384, 6), (512, 8), (768, 12)]  # (width, layers); 256x4 is the current 3.2M model
BATCHES = [256, 1024]  # windows of 128 ticks per step
GPUS = ["L4", "A100-80GB", "H100"]

if modal is not None:
    app = modal.App("brawl-lab-bench")
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch", "numpy")
             .add_local_python_source("brawl_lab"))


def run(device, warmup=8, steps=25):
    import torch
    from torch import nn
    from brawl_lab.state_policy import Policy
    sync = torch.cuda.synchronize if device == "cuda" else torch.mps.synchronize
    out = []
    for width, layers in CONFIGS:
        for batch in BATCHES:
            torch.manual_seed(0)
            model = Policy(74, 33, width, layers, heads=max(4, width // 64), window=128).to(device)
            optim = torch.optim.AdamW(model.parameters(), lr=3e-4)
            x = torch.randn(batch, 128, 74, device=device)
            y = torch.randint(0, 33, (batch, 128), device=device)
            try:
                for i in range(warmup + steps):
                    if i == warmup:
                        sync()
                        start = time.perf_counter()
                    with torch.autocast(device, dtype=torch.bfloat16):
                        logits = model(x)
                    loss = nn.functional.cross_entropy(logits.float().flatten(0, 1), y.flatten())
                    optim.zero_grad(set_to_none=True)
                    loss.backward()
                    optim.step()
                sync()
                ms = (time.perf_counter() - start) / steps * 1000
            except RuntimeError as error:  # e.g. out of memory on a small GPU
                ms = None
                print(f"{width}x{layers} batch {batch}: {error}", file=sys.stderr)
            params = sum(p.numel() for p in model.parameters())
            out.append({"width": width, "layers": layers, "params_m": round(params / 1e6, 1), "batch": batch,
                        "ms_per_step": None if ms is None else round(ms, 2),
                        "windows_per_s": None if ms is None else round(batch / ms * 1000)})
            del model, optim
    return out


if modal is not None:
    @app.function(image=image, gpu="L4", timeout=1800)
    def bench(gpu: str):
        import torch
        return {"gpu": gpu, "device_name": torch.cuda.get_device_name(0), "results": run("cuda")}


    @app.local_entrypoint()
    def main():
        calls = [bench.with_options(gpu=g).spawn(g) for g in GPUS]
        results = [c.get() for c in calls]
        path = Path("runs/modal-bench.json")
        old = json.loads(path.read_text()) if path.exists() else {}
        old.update({r["gpu"]: r for r in results})
        path.write_text(json.dumps(old, indent=1))
        for r in results:
            print(r["gpu"], r["device_name"])
            for row in r["results"]:
                print(f"  {row['params_m']:>5}M  batch {row['batch']:>4}: {row['ms_per_step']} ms/step, {row['windows_per_s']} windows/s")


if __name__ == "__main__" and "--local" in sys.argv:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    BATCHES = [256]  # the largest model at 1,024 windows would not fit comfortably next to everything else on 24 GB
    result = {"gpu": "Mac MPS", "results": run("mps")}
    path = Path("runs/modal-bench.json")
    old = json.loads(path.read_text()) if path.exists() else {}
    old["Mac MPS"] = result
    path.write_text(json.dumps(old, indent=1))
    for row in result["results"]:
        print(f"  {row['params_m']:>5}M  batch {row['batch']:>4}: {row['ms_per_step']} ms/step, {row['windows_per_s']} windows/s")
