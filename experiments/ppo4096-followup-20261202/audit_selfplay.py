"""Audit the locally archived two-player recordings and the PPO update chain."""
import json
from pathlib import Path
import statistics
import zlib

import numpy as np
import torch
from brawl_lab import state_v6
from brawl_lab.collector_dataset import record_dtype
from brawl_lab.state_arena import score
from collect_selfplay import digest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "runs/selfplay-256-20261203"
PARENT = HERE.parents[1] / "runs/ppo-bots-20261128/round-512"


def read(path):
    return json.loads(path.read_bytes())


def check_player(sidecar, slot, seed, policy, raw, header, record, ticks):
    with np.load(sidecar, allow_pickle=False) as side:
        meta = json.loads(str(side["meta"]))
        assert (meta["behavior_sha256"], meta["sampling_seed"], meta["mode"], meta["commit"]) == (policy, seed, "sample", 1)
        assert meta.get("slot", slot) == slot
        assert np.array_equal(side["t"], ticks)
        assert (side["action_logp"] <= 0).all() and np.isfinite(side["action_logp"]).all()
        assert len(side["action_logp"]) == len(ticks)
        key = f"e{header['entity_ids'][slot]}_" + header["layout"]["aliases"]["input_mask"]
        assert np.array_equal(raw[key][1:].astype("int64") & 1023, side["mask"][:-1])
        sample = side["input_t"]
        indexes = np.searchsorted(ticks, sample)
        assert len(sample) > 0 and np.array_equal(ticks[indexes], sample)
        live = {key: side["input_" + key] for key in (*state_v6.PER_TICK, "static")}
        for i, index in enumerate(indexes):
            expected = state_v6.chunk_of(record, index, 1, slot)
            for key in live:
                assert np.array_equal(live[key][i], expected[key], equal_nan=True), (sidecar, key, sample[i])
        return len(sample)


def audit_batch(n, entries, learner, opponent, weights):
    batch = ROOT / f"train-{n:02d}/batch-01"
    recordings = batch / "diagnostics/rolling"
    manifest = read(batch / "rollouts/manifest.json")
    assert read(batch / "schedule.json") == entries and manifest["behavior_sha256"] == learner
    rows = read(recordings / "result.json")["matches"]
    assert len(rows) == len(entries) == len(manifest["games"]) == 8
    samples = 0
    actions = 0
    rewards = []
    for i, (entry, row, game) in enumerate(zip(entries, rows, manifest["games"], strict=True), 1):
        lane = recordings / f"BrawlhallaAirBoat{i}"
        accepted = read(lane / "accepted.json")
        assert accepted["row"] == row and accepted["checkpoint"] == learner and game["fixture"] == entry
        hfile = lane / "matches" / row["file"]
        header = read(hfile)
        assert header["self_play"] and header["config"]["entry"] == entry
        scored = score(hfile)
        assert scored["complete"] and scored["benchmark_valid"] and scored["applied_match"] == 1
        assert all(scored[k] == row[k] for k in ("outcome", "damage_dealt", "damage_taken", "stocks_taken", "stocks_lost"))
        rawfile = hfile.with_suffix(".bin.z")
        packed = lane / "parity-recordings" / hfile.with_suffix(".npz").name
        own = hfile.with_suffix(".policy.npz")
        other = hfile.with_suffix(".policy.opponent.npz")
        for path in (rawfile, packed, hfile, own):
            assert digest(path) == game["raw_sha256"][path.name]
        proof = read(lane / "opponent-parity.json")
        assert digest(other) == proof["sha256"] and proof["policy_sha256"] == opponent
        raw = np.frombuffer(zlib.decompress(rawfile.read_bytes()), dtype=record_dtype(header))
        raw = raw[raw["t"] >= header["result"]["match_start"]]
        ticks = raw["t"].astype("int64") - header["result"]["match_start"]
        record = state_v6.record_from_npz(packed, weights["vocab"], weights["assets"], first_four_powers=True)
        slot = entry["policy_slot"]
        samples += check_player(own, slot, entry["policy_rng_seed"], learner, raw, header, record, ticks)
        count = check_player(other, 1-slot, entry["opponent_rng_seed"], opponent, raw, header, record, ticks)
        assert count == proof["observation_samples"] and proof["applied"] == game["actions"] == len(ticks)-1
        samples += count
        path = batch / "rollouts" / game["file"]
        assert digest(path) == game["sha256"]
        with np.load(path, allow_pickle=False) as rollout:
            reward = float(rollout["rewards"].sum(dtype=np.float64))
        assert np.isclose(reward, game["events"]["reward"], atol=1e-4)
        rewards.append(reward)
        actions += game["actions"]
    return dict(round=n, games=8, actions=actions, combined_observation_samples=samples,
                applied_controls_per_player=actions, returns=rewards, mean_return=statistics.mean(rewards))


def main():
    if not __debug__:
        raise RuntimeError("Assertions are required for the audit")
    plan = read(HERE / "selfplay.json")
    cp = plan["checkpoint"]
    frozen = learner = cp["checkpoint_sha256"]
    assert digest(PARENT/"policy.pt") == frozen and digest(PARENT/"optimizer.pt") == cp["optimizer_sha256"]
    weights = torch.load(PARENT/"policy.pt", map_location="cpu", weights_only=True, mmap=True)
    step = cp["checkpoint_step"]
    results = []
    for n, entries in enumerate(plan["rounds"], 1):
        train = ROOT / f"train-{n:02d}"
        if not train.exists():
            break
        for name in (train.name, f"update-{n:02d}"):
            archive = ROOT / "archives" / (name + ".tar")
            if (ROOT / name).exists():
                assert digest(archive) == archive.with_suffix(".sha256").read_text().strip()
        result = audit_batch(n, entries, learner, frozen, weights)
        results.append(result)
        update = ROOT / f"update-{n:02d}"
        if not (update/"complete.json").exists():
            break
        marker = read(update/"complete.json")
        assert marker["parent_sha256"] == learner and marker["opponent_sha256"] == frozen
        assert marker["round"] == 512+n and marker["games"] == 8 and marker["actions"] == result["actions"]
        assert marker["manifest_sha256"] == digest(train/"batch-01/rollouts/manifest.json")
        assert marker["policy_updates"] > 0 and marker["checkpoint_step"] == step + marker["policy_updates"]
        assert len(marker["replay_checks"]) == 8 and all(x["max_absolute_logp_error"] <= .01 and
                                                      x["mean_absolute_logp_error"] <= .0003 for x in marker["replay_checks"])
        learner = marker["checkpoint_sha256"]
        assert digest(update/"policy.pt") == learner and digest(update/"optimizer.pt") == marker["optimizer_sha256"]
        optimizer = torch.load(update/"optimizer.pt",map_location="cpu",weights_only=True,mmap=True)
        assert optimizer["checkpoint_sha256"] == learner and optimizer["actor"]["state"] and optimizer["critic"]["state"]
        step = marker["checkpoint_step"]
        result["update"] = {k:marker[k] for k in ("policy_updates","checkpoint_step","checkpoint_sha256","seconds","post_update_behavior_kl")}
    output = ROOT/"audited-rounds.json"
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(results, indent=2)+"\n")
    temp.replace(output)
    print(json.dumps(results[-1] if results else {}))


if __name__ == "__main__":
    main()
