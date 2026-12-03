"""Training FLOPs per step for the v5 shapes (counted with torch's FlopCounterMode on one real chunk), and a short
training-speed check of the 29M on this Mac's GPU (MPS). One DAgger r1 match is the input; nothing leaves the Mac.

  uv run python experiments/flops_bench.py [--mps-batches 32 64] [--steps 10]
"""
import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

from brawl_lab import state_v5 as v5
from brawl_lab import train_v5 as tr

SHAPES = [(512, 8, 8), (768, 12, 12), (1024, 16, 16)]
SEQ, CHUNK, BURN = 512, 4, 128


def batch_of(rec, n, device):
    c = tr.make_chunk(rec, 1000, SEQ + CHUNK, 0)
    c["start"] = 1000  # a mid-match chunk: the first BURN ticks are context only, as in training
    return tr.split_batch(tr.stack([c] * n, SEQ), SEQ, CHUNK, BURN, device)


def train_step(model, optim, batch, weights, amp, device):
    inputs, y, _, scored = batch
    with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
        logits = model(inputs)
    loss, _ = tr.losses(logits, y, scored, weights)
    optim.zero_grad(set_to_none=True)
    loss.backward()
    optim.step()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mps-batches", type=int, nargs="*", default=[32, 64])
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()
    init = torch.load("runs/modal/v5-512x8/policy-best.pt", map_location="cpu", weights_only=False)
    vocab = init["vocab"]
    rec = v5.record_from_npz(sorted(Path("data/state/dagger/r1").glob("*.npz"))[0].read_bytes(), vocab)
    weights = torch.ones(CHUNK)
    out = {"flops_per_chunk": {}}
    for width, layers, heads in SHAPES:
        torch.manual_seed(0)
        model = v5.Policy(len(vocab["legends"]), len(vocab["stages"]), width, layers, heads, 128, CHUNK)
        optim = torch.optim.AdamW(model.parameters(), lr=1e-4)
        counter = FlopCounterMode(display=False)
        with counter:
            train_step(model, optim, batch_of(rec, 1, "cpu"), weights, False, "cpu")
        by_op = {str(k): v for k, v in counter.get_flop_counts()["Global"].items()}
        params = sum(p.numel() for p in model.parameters())
        out["flops_per_chunk"][f"{width}x{layers}"] = {"params": params, "total": counter.get_total_flops(),
                                                       "by_op": by_op}
        print(json.dumps({f"{width}x{layers}": out["flops_per_chunk"][f"{width}x{layers}"]}), flush=True)
    if args.mps_batches and torch.backends.mps.is_available():
        model = v5.Policy(len(vocab["legends"]), len(vocab["stages"]), **init["config"]).to("mps")
        model.load_state_dict(init["model"])
        optim = torch.optim.AdamW(model.parameters(), lr=1e-4)
        w = weights.to("mps")
        out["mps"] = []
        for n in args.mps_batches:
            for amp in (True, False):
                batch = batch_of(rec, n, "mps")
                for i in range(3 + args.steps):
                    if i == 3:
                        torch.mps.synchronize()
                        start = time.perf_counter()
                    train_step(model, optim, batch, w, amp, "mps")
                torch.mps.synchronize()
                ms = (time.perf_counter() - start) / args.steps * 1000
                row = {"batch": n, "bf16": amp, "ms_per_step": round(ms, 1),
                       "tokens_per_second": round(n * SEQ / ms * 1000)}
                out["mps"].append(row)
                print(json.dumps(row), flush=True)
    Path("runs/logs/flops_bench.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
