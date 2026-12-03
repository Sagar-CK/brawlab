"""How long one live decision takes, split into CPU preprocessing and the model step, and how the model step scales
with batch size (one shared server for several copies). Uses the request a copy left in its bridge folder."""
import sys, time
from pathlib import Path
import numpy as np, torch
from brawl_lab import state_play, state_v5

ckpt = Path(sys.argv[1]); req = Path(sys.argv[2]).expanduser().read_bytes()
request = state_play.parse(req)
print("request version", request["version"], "t", request["t"], "entities", len(request["entities"]))
model, vocab, *_ = state_play.load_model(ckpt, 2)
dev = "mps"
model.to(dev)
fast = state_v5.FastStep(model).to(dev).eval()
compiled = torch.compile(fast.step, dynamic=False)
torch._dynamo.config.cache_size_limit = 16

def prep(player, request, t):
    r = dict(request, t=t)
    entities, index = r["entities"], r["index"]
    status = {name: np.array([[c[k] for c in r["columns"]]], dtype=np.float64) for k, name in enumerate(r["column_names"])}
    items, powers, platforms, spawner = player.relative_world(r["world"], t)
    rec = state_v5.build(np.array([t]), player.row(entities), status, items[None], powers[None], platforms[None], spawner[None], [int(e[0]) for e in entities])
    rec["legends"] = np.array([player.legends.get(state_v5.norm(n), 0) for n in r["legends"]], np.int16)
    rec["stage"] = np.int16(player.stages.get(state_v5.norm(r["stage"]), 0))
    rec["levels"] = np.array([8 if j == index else 0 for j in range(len(entities))], np.int16)
    return fast.pack(state_v5.chunk_of(rec, 0, 1, index))

player = state_play.PlayerV5(model, vocab, 8, "sample", 1.0, np.random.default_rng(0), fast=fast, stepper=compiled)
for i in range(50): prep(player, request, 16 * i)
t0 = time.perf_counter(); n = 300
for i in range(n): x = prep(player, request, 16 * i)
print(f"preprocessing (build + chunk + pack): {(time.perf_counter() - t0) / n * 1e3:.3f} ms per decision")
# full PlayerV5.step at batch 1 (includes the model, .cpu() and sampling)
for i in range(30): player.step(dict(request, t=16 * i))
t0 = time.perf_counter()
for i in range(n): player.step(dict(request, t=16 * (i + 30)))
print(f"full PlayerV5.step, batch 1: {(time.perf_counter() - t0) / n * 1e3:.3f} ms")
for B in (1, 2, 3, 4, 6, 8):
    for name, fn in (("eager", fast.step), ("compiled", compiled)):
        cache = fast.new_cache(B, dev)
        xb = torch.from_numpy(np.stack([x] * B)).to(dev)
        with torch.inference_mode():
            for _ in range(20): fn(torch.from_numpy(np.stack([x] * B)).to(dev), cache).cpu()
            t0 = time.perf_counter()
            for _ in range(200): fn(torch.from_numpy(np.stack([x] * B)).to(dev), cache).cpu()
        dt = (time.perf_counter() - t0) / 200 * 1e3
        print(f"model step B={B} {name}: {dt:.3f} ms per call, {dt / B:.3f} ms per game")
