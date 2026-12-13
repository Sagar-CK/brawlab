"""Rebuild the fresh Chosen comparison from the two archived, scored suites."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from brawl_lab.chosen_followup import compare
from brawl_lab.state_arena import score


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PPO = REPO / "runs/ppo-bots-20261128"
CHOSEN = REPO / "runs/chosen-followup-20261201"
FIGURES = REPO / "docs/figures/chosen-followup-20261201"
SCORE_FIELDS = (
    "outcome", "match_points", "stocks_taken", "stocks_lost", "damage_dealt",
    "damage_taken", "seconds", "applied_match", "policy_decisions",
    "setup_checks", "benchmark_valid", "complete",
)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parity_samples(area, row):
    [parity] = read(area / "input-parity.json")
    assert parity["file"] == row["file"] and parity["slot"] == row["policy_slot"]
    assert parity["samples"] > 0 and not parity["errors"]
    assert not parity["training_conversion_differences"] and not parity["offset_checks"]["mismatches"]
    assert parity["input_precision"] == "collector3-f32-v1"
    assert max(parity["max_abs_by_feature"].values()) == 0
    return parity["samples"]


def training_audit():
    rounds = read(HERE / "through-4096.json")["train_rounds"]
    parent = read(PPO / "round-256/complete.json")
    seen = set()
    actions = updates = samples = 0
    replay_max = 0.0
    for n in range(257, 513):
        folder = PPO / f"train-{n}"
        archive = PPO / "archives" / f"train-{n}.tar"
        assert sha(archive) == read(archive.with_suffix(".json"))["sha256"]
        release = read(PPO / f"round-{n}/complete.json")
        manifest = folder / "rollouts/manifest.json"
        packed = read(manifest)
        assert release["round"] == n and release["manifest_sha256"] == sha(manifest)
        assert release["parent_sha256"] == parent["checkpoint_sha256"] == packed["behavior_sha256"]
        assert packed["reward"] == {"damage": .01, "life": 1, "self_destruct": 1, "win": 0}
        assert release["checkpoint_step"] == parent["checkpoint_step"] + release["policy_updates"]
        assert len(bytes.fromhex(release["optimizer_sha256"])) == 32 and release["call_id"]
        frozen = rounds[n - 1]
        assert read(folder / "schedule.json") == frozen
        [result] = folder.glob("diagnostics/*/result.json")
        rows = read(result)["matches"]
        by_fixture = {(r["setup_id"], r["policy_slot"]): r for r in rows}
        assert release["games"] == len(rows) == len(by_fixture) == len(packed["games"]) == len(frozen) == 8
        assert len(release["replay_checks"]) == 8
        for check in release["replay_checks"]:
            assert 0 <= check["mean_absolute_logp_error"] <= 0.0003
            assert 0 <= check["max_absolute_logp_error"] <= 0.01
            replay_max = max(replay_max, check["max_absolute_logp_error"])
        assert sum(g["actions"] for g in packed["games"]) == release["actions"]
        for game in packed["games"]:
            entry = game["fixture"]
            key = entry["setup_id"], entry["policy_slot"]
            assert entry in frozen and key not in seen
            seen.add(key)
            row = by_fixture[key]
            assert row["complete"] and row["benchmark_valid"] and row["applied_match"] == 1
            [header] = result.parent.glob(f"*/matches/{row['file']}")
            assert read(header)["config"]["entry"] == entry
            recomputed = score(header)
            assert all(row[k] == recomputed[k] for k in SCORE_FIELDS), header
            samples += parity_samples(header.parents[1], row)
            assert sha(manifest.parent / game["file"]) == game["sha256"]
            for filename, expected in game["raw_sha256"].items():
                [record] = header.parents[1].glob(f"*/{filename}")
                assert sha(record) == expected
        actions += release["actions"]
        updates += release["policy_updates"]
        parent = release
    assert len(seen) == 2048
    return dict(new_rounds=256, games=len(seen), actions=actions, updates=updates,
                parity_samples=samples, max_absolute_logp_error=replay_max)


def schedule():
    path = HERE / "through-4096.json"
    assert sha(path) == "5193db273d7568ef88f62b5284b0ad60ed17cc4cdab1cae62da763a0fd0fd0a6"
    plan = read(path)
    fixtures = plan["chosen_comparison"]["fixtures"]
    previous = [row for group in plan["train_rounds"] for row in group]
    banks = HERE.parent / "size-pilot-20261115"
    for name in ("development-bank.json", "final-bank.json"):
        previous.extend(read(banks / name)["setups"])
    previous.extend(read(HERE.parent / "ppo-smoke-20261128/schedule.json"))
    old_seeds = {r[k] for r in previous for k in ("seed", "policy_rng_seed")}
    old_seeds.update(r["seed"] for r in read(banks / "data-contract.json")["matches"])
    for f in HERE.parent.glob("v6-eval-*.json"):
        old_seeds.update(r["seed"] for r in read(f))
    old_matchups = {(r["stage"], *sorted(r["legends"])) for r in previous}
    for r in fixtures:
        assert old_seeds.isdisjoint((r["seed"], r["policy_rng_seed"]))
        assert (r["stage"], *sorted(r["legends"])) not in old_matchups
    return fixtures


def audit_group(games, group, frozen, release):
    name = f"final-{group:02d}"
    arm = f"ppo{games}"
    archive = CHOSEN / "archives" / f"{arm}_{name}.tar"
    receipt = read(archive.with_suffix(".json"))
    assert sha(archive) == receipt["sha256"] and archive.stat().st_size == receipt["size"]
    directory = CHOSEN / arm / name
    assert read(directory / "schedule.json") == frozen
    trial = directory / "diagnostics/rolling"
    rows = read(trial / "result.json")["matches"]
    assert len(frozen) == len(rows) == receipt["records"]
    for lane, (entry, row) in enumerate(zip(frozen, rows, strict=True), 1):
        area = trial / f"BrawlhallaAirBoat{lane}"
        proof = read(area / "accepted.json")
        assert proof["checkpoint"] == release["checkpoint_sha256"] and proof["row"] == row
        header = area / "matches" / row["file"]
        config = read(header)["config"]
        assert config["entry"] == entry and config["forced_seed"] == entry["seed"]
        assert (config["mode"], config["lives"], config["difficulty"]) == ("1v1StockRanked", 3, [8, 8])
        for k in ("setup_id", "seed", "policy_slot", "stage"):
            assert row[k] == entry[k], (header, k)
        assert row["level"] == entry["opponent_level"] == 8 and row["cadence_ms"] == [16]
        recomputed = score(header)
        assert all(row[k] == recomputed[k] for k in SCORE_FIELDS), header
        assert row["complete"] and row["benchmark_valid"] and row["applied_match"] == 1
        samples = parity_samples(area, row)
        with np.load(header.with_suffix(".policy.npz")) as side:
            meta = json.loads(str(side["meta"]))
        assert meta["step"] == release["checkpoint_step"] and meta["behavior_sha256"] == proof["checkpoint"]
        assert meta["sampling_seed"] == entry["policy_rng_seed"] and meta["as_level"] == 8
        assert (meta["mode"], meta["temperature"], meta["window"], meta["commit"]) == ("sample", 1, 32, 1)
        assert meta["input_precision"] == "collector3-f32-v1"
        yield dict(training_games=games, **{k: row[k] for k in (
            "setup_id", "policy_slot", "seed", "stage", "level", "outcome", "match_points",
            "damage_dealt", "damage_taken", "stocks_taken", "stocks_lost", "seconds",
            "policy_decisions", "policy_ms_median",
        )}, parity_samples=samples)


def main():
    if not __debug__:
        raise RuntimeError("Run the audit with assertions enabled")
    fixtures = schedule()
    training = training_audit()
    arms = {}
    hashes = {}
    for games in (2048, 4096):
        folder = PPO / f"round-{games // 8}"
        release = read(folder / "complete.json")
        assert sha(folder / "policy.pt") == release["checkpoint_sha256"]
        assert sha(folder / "optimizer.pt") == release["optimizer_sha256"]
        hashes[games] = {k: release[k] for k in ("checkpoint_step", "checkpoint_sha256", "optimizer_sha256")}
        arms[games] = [
            row for offset in range(0, len(fixtures), 8)
            for row in audit_group(games, 1 + offset // 8, fixtures[offset:offset + 8], release)
        ]
    summary = compare(arms, fixtures)
    records = arms[2048] + arms[4096]
    FIGURES.mkdir(parents=True, exist_ok=True)
    with (FIGURES / "matches.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=tuple(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    report = dict(setups=50, games_per_policy=100,
                  interval_method="50,000 paired bootstrap samples of 50 setups, keeping both slots and both checkpoints together",
                  checkpoints=hashes, training=training, comparison=summary,
                  parity_samples=sum(r["parity_samples"] for r in records))
    (FIGURES / "review.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
