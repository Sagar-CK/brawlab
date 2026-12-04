"""Recompute each checkpoint's next-button probabilities on the same recorded games.

Every checkpoint reads the identical recorded inputs, tick by tick, with the 32-tick history
it would have had in live play. Nothing is replayed in the game: these are the buttons each
checkpoint would have sampled from at moments that some other policy actually reached.

Per game and checkpoint the cache holds, for every tick, the probability that the next mask
contains each button, contains Light or Heavy, and equals the mask already held.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from common import ATTACK, CACHE, GAMES, key, load_index, load_policy, log_probabilities, observation

BITS = torch.tensor([[mask >> bit & 1 for bit in range(10)] for mask in range(1024)], dtype=torch.float64)
HAS_ATTACK = torch.tensor([mask & ATTACK != 0 for mask in range(1024)], dtype=torch.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", default="development")
    parser.add_argument("--played-by", default="", help="comma-separated checkpoints whose games to read")
    parser.add_argument("--checkpoints", default=",".join(map(str, GAMES)))
    parser.add_argument("--fixtures-every", type=int, default=1, help="keep every n-th fixture, as edits.py does")
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    shard, shards = map(int, args.shard.split("/"))
    played_by = {int(n) for n in args.played_by.split(",") if n}
    fixtures = sorted({(e["setup_id"], e["policy_slot"]) for e in load_index(args.index)})[::args.fixtures_every]
    index = [e for e in load_index(args.index) if (not played_by or e["games"] in played_by)
             and (e["setup_id"], e["policy_slot"]) in fixtures]
    index = [e for i, e in enumerate(index) if i % shards == shard]
    out = CACHE / "outputs" / args.index
    out.mkdir(parents=True, exist_ok=True)
    for games in map(int, args.checkpoints.split(",")):
        policy, checkpoint = load_policy(games, args.threads)
        started, ticks = time.time(), 0
        for entry in index:
            path = out / f"{key(entry)}__c{games:04d}.npz"
            if path.exists():
                continue
            obs = observation(entry, checkpoint)
            logp = log_probabilities(policy, obs)
            p = logp.exp()
            held = torch.from_numpy(obs["mask"][:, 0].astype(np.int64)) & 1023
            np.savez_compressed(path.with_suffix(".tmp.npz"),
                                buttons=(p @ BITS).numpy().astype(np.float32),
                                attack=(p @ HAS_ATTACK).numpy().astype(np.float32),
                                repeat=p.gather(1, held[:, None])[:, 0].numpy().astype(np.float32),
                                entropy=(-(p * logp).sum(1)).numpy().astype(np.float32))
            path.with_suffix(".tmp.npz").rename(path)
            ticks += len(held)
        print(f"checkpoint {games}: {ticks} ticks in {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
