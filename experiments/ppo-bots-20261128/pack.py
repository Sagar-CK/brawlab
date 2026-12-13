"""Verify Boat's raw evidence and export the two played trajectories for one update."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np
import torch

from brawl_lab import state_v6
from brawl_lab.collector_dataset import record_dtype
from brawl_lab.ppo_core import RewardWeights, per_tick_rewards
from brawl_lab.state_arena import score

HERE = Path(__file__).resolve().parent
RESERVED = HERE.parent / "size-pilot-20261115/reserved-seeds.json"
PARENT_SHA = "b23cb18ea5281dbc80f32ed99eca93cdd31e29408645d51f7d99ecafdc15d9c9"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def export(folder, *, source=None, parent_sha=PARENT_SHA, schedule_file=HERE / "schedule.json",
           reserved_file=RESERVED, expected_games=2):
    source = source or folder / "parent.pt"
    require(sha(source) == parent_sha, "unexpected behavior checkpoint")
    weights = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    schedule = json.loads(schedule_file.read_bytes())
    reserved = {r["seed"] for r in json.loads(reserved_file.read_bytes())}
    key = lambda e: (e["setup_id"], e["policy_slot"])
    fixtures = {key(e): e for e in schedule}
    require(len(fixtures) == len(schedule) == expected_games and {f["policy_slot"] for f in schedule} == {0, 1},
            "incomplete schedule")
    require(reserved.isdisjoint(f["seed"] for f in schedule), "reserved evaluation seed")
    require(reserved.isdisjoint(f["policy_rng_seed"] for f in schedule), "reserved sampling seed")
    [result] = folder.glob("diagnostics/*/result.json")
    rows = json.loads(result.read_bytes())["matches"]
    require(len(rows) == len(fixtures) and {key(r) for r in rows} == set(fixtures), "incomplete rollout")
    target = folder / "rollouts"
    target.mkdir(exist_ok=True)
    manifest = []
    for index, row in enumerate(sorted(rows, key=key)):
        slot = row["policy_slot"]
        entry = fixtures[key(row)]
        [header] = result.parent.glob("*/matches/" + row["file"])
        h = json.loads(header.read_bytes())
        require(entry == h["config"]["entry"], "game fixture differs")
        scored = score(header)
        require(scored["complete"] and scored["benchmark_valid"] and scored["applied_match"] == 1, "invalid game")
        sidecar = header.with_suffix(".policy.npz")
        packed = header.parent.parent / "parity-recordings" / header.with_suffix(".npz").name
        [parity] = json.loads((header.parent.parent / "input-parity.json").read_bytes())
        require(parity["file"] == header.name and parity["samples"] > 0 and not parity["errors"]
                and not parity["training_conversion_differences"] and max(parity["max_abs_by_feature"].values()) == 0,
                "recording inputs differ from the game")
        rec = state_v6.record_from_npz(packed, weights["vocab"], weights["assets"], first_four_powers=True)
        with np.load(sidecar, allow_pickle=False) as live, np.load(packed, allow_pickle=False) as game:
            meta = json.loads(str(live["meta"]))
            require((meta["behavior_sha256"], meta["mode"], meta["commit"], meta["temperature"], meta["window"],
                     meta["input_precision"], meta["sampling_seed"]) ==
                    (parent_sha, "sample", 1, 1, 32, "collector3-f32-v1", entry["policy_rng_seed"]), "wrong behavior")
            t = live["t"]
            require(np.array_equal(game["t_ms"], t) and t[0] == 0 and np.all(np.diff(t) == 16), "tick mismatch")
            actions, logp = live["mask"], live["action_logp"]
            require(len(actions) == len(logp) == len(t) and np.isfinite(logp).all() and (logp <= 0).all(), "incomplete probabilities")
            # Confirm the selected mask against the actual game control word (including on absent-fighter ticks).
            raw = np.frombuffer(zlib.decompress(header.with_suffix(".bin.z").read_bytes()), dtype=record_dtype(h))
            raw = raw[raw["t"] >= h["result"]["match_start"]]
            ids = h["entity_ids"]
            applied = raw[f"e{ids[slot]}_" + h["layout"]["aliases"]["input_mask"]].astype("int64") & 1023
            require(np.array_equal(actions[:-1], applied[1:]), "applied action mismatch")
            # Use the uncensored recorder damage values, including transitions through a knockout.
            damage = np.column_stack([raw[f"e{i}_" + h["layout"]["aliases"]["damage"]] for i in ids])
            stocks = game["state"][:, :, list(game["fields"]).index("stocks")]
            rewards, events = per_tick_rewards(damage, stocks, slot, RewardWeights())
            kos = Counter(k["id"] for k in h["result"]["kos"])
            require((events["lives_taken"], events["lives_lost"]) == (kos[ids[1-slot]], kos[ids[slot]]),
                    "KO and reward counts differ")
        terminated = h["result"]["reason"] != "max_match_sim_ms" or any(f["life_state"] == 7 for f in h["result"]["final"])
        sample = target / (f"slot-{slot}.npz" if expected_games == 2 else f"game-{index:02d}.npz")
        np.savez_compressed(sample, **state_v6.chunk_of(rec, 0, len(t), slot), actions=actions[:-1],
                            logp=logp[:-1], rewards=rewards, terminated=terminated)
        manifest.append(dict(file=sample.name, sha256=sha(sample), fixture=entry, actions=len(rewards),
                             terminated=terminated, outcome=row["outcome"], input_checks=parity["samples"],
                             events=events, raw_sha256={p.name: sha(p) for p in
                             (header, header.with_suffix(".bin.z"), sidecar, packed)}))
    (target / "manifest.json").write_text(json.dumps(dict(behavior_sha256=parent_sha, reward=RewardWeights().as_dict(),
                                                          games=manifest), indent=2) + "\n")
    return [(m["file"], m["actions"]) for m in manifest]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(export(parser.parse_args().folder))
