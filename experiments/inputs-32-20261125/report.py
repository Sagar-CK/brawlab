"""Audit the two frozen input tests and compare their games with prior controls."""

import csv
import hashlib
import json
import runpy
from collections import Counter
from pathlib import Path
import sys
import zlib

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HISTORY = HERE.parent / "history-32-20261124"
OUT = ROOT / "docs/figures/inputs-20261125"
sys.path.insert(0, str(ROOT))
from brawl_lab.collector_dataset import record_dtype

# Load the same paired, setup-stratified comparison used in the history study.
paired_scores = runpy.run_path(str(HISTORY / "report.py"))["paired_scores"]
FULL = "w256-h32-entity-s101-4h"
BOT = "chosen-reference"
MASKS = ("loose-weapons", "opponent-buttons")
LEVELS = (1, 3, 4, 5, 6, 7, 8)
RADII = (75, 100, 150)
# WeaponCrate and equippable weapon types in the frozen game build.
WEAPONS = (1, 102, 103, 106, 107, 115, 116, 118, 120, 123, 127, 130, 133, 143, 146, 165)


def read(path):
    return json.loads(path.read_bytes())


def key(row):
    return row["setup_id"], int(row["policy_slot"])


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def pickup_encounters(rec, h, slot):
    """One opportunity per continuous visit within radius of any resting/falling weapon."""
    eid = h["entity_ids"][slot]
    fighter = f"e{eid}_"
    alias = h["layout"]["aliases"]
    held = rec[fighter + "X:held_kind"]
    present = rec[fighter + "present"].astype(bool)
    alive = (rec[fighter + alias["life_state"]] == 0) & present
    x, y = (rec[fighter + alias[k]] for k in ("x", "y"))
    slots = h["layout"]["WORLD"]["K_ITEMS"]
    assert rec["w_n_items"].max() <= slots

    def items(name):
        return np.column_stack([rec[f"it{i}_{name}"] for i in range(slots)])

    ids, uid, created = (items(n) for n in ("item_id", "uid", "created"))
    exists, state = items("present").astype(bool), items("state")
    weapon = exists & np.isin(ids, WEAPONS)
    loose = weapon & np.isin(state, (0, 2))
    squared_distance = (items("x") - x[:, None]) ** 2 + (items("y") - y[:, None]) ** 2
    other = f"e{h['entity_ids'][1 - slot]}_"
    other_held = rec[other + "X:held_kind"]
    acquired = (held[:-1] == 0) & (held[1:] == 1) & alive[:-1] & alive[1:]
    other_acquired = (other_held[:-1] == 0) & (other_held[1:] == 1)

    # Item slots can reorder. Link the item by type and the two logged creation identifiers.
    def identities(tick, selected):
        return set(zip(ids[tick, selected], uid[tick, selected], created[tick, selected]))

    rows = []
    for radius in RADII:
        close = loose & (squared_distance <= radius**2)
        eligible = alive & (held == 0) & close.any(axis=1)
        # Last-tick encounters still open at the end of a game are censored.
        ends = np.flatnonzero(eligible[:-1] & ~eligible[1:])
        confirmed = unresolved = 0
        for t in ends[acquired[ends]]:
            picked = weapon[t + 1] & (state[t + 1] == 7)
            matching = identities(t, close[t]) & identities(t + 1, picked)
            if len(matching) == 1 and not other_acquired[t]:
                confirmed += 1
            else:
                unresolved += 1
        rows.append(
            dict(
                radius=radius,
                encounters=len(ends),
                pickups=confirmed,
                unresolved=unresolved,
                censored=int(eligible[-1]),
            )
        )
    return rows


def audit_run(folder, arm, fixtures, include_pickups, *, endpoint_seconds=14400, include_stocks=False):
    receipt = read(folder / "complete.json")
    assert receipt["endpoint_seconds"] == endpoint_seconds
    assert read(folder / "schedule.json") == list(fixtures.values())
    status = read(folder / "status.json")
    assert (status["state"], status["accepted"], status["total"]) == ("complete", 70, 70)
    for line in (folder / "raw-sha256.txt").read_text().splitlines():
        digest, name = line.split("  ", 1)
        with (folder / name).open("rb") as file:
            assert hashlib.file_digest(file, "sha256").hexdigest() == digest, name
    scores, pickups = [], []
    samples = controls = 0
    for result in sorted(folder.glob("diagnostics/adaptive-entity-*/result.json")):
        batch = read(result)
        assert batch["arm"] == arm and batch["instances"] == 8
        expected = {r["file"]: r for r in batch["matches"]}
        for parity_file in result.parent.glob("*/input-parity.json"):
            for check in read(parity_file):
                r = expected.pop(check["file"])
                assert (
                    r["benchmark_valid"]
                    and r["complete"]
                    and r["applied_match"] == 1
                    and not r["setup_checks"]
                )
                assert not check["errors"] and not check["training_conversion_differences"]
                assert (
                    check["offset_checks"]["mismatches"] == 0
                    and max(check["max_abs_by_feature"].values()) == 0
                )
                p = parity_file.parent / "matches" / r["file"]
                h = read(p)
                fixture = fixtures[key(r)]
                slot = fixture["policy_slot"]
                assert h["config"]["entry"] == fixture and r["level"] == fixture["opponent_level"]
                eid = h["entity_ids"][slot]
                assert (
                    check["slot"] == h["policy"]["entity_index"] == slot and h["policy"]["entity_id"] == eid
                )
                rec = np.frombuffer(
                    zlib.decompress(p.with_suffix(".bin.z").read_bytes()), dtype=record_dtype(h)
                )
                result_data = h["result"]
                rec = rec[rec["t"] >= result_data["match_start"]]
                assert len(rec) == h["ticks"]["n"] and np.all(np.diff(rec["t"]) == 16)
                with np.load(p.with_suffix(".policy.npz"), allow_pickle=False) as side:
                    meta = json.loads(str(side["meta"]))
                    assert (
                        meta["step"] == receipt["step"]
                        and Path(meta["checkpoint"]).name == receipt["checkpoint"]
                    )
                    assert meta["sampling_seed"] == fixture["policy_rng_seed"] and meta["mode"] == "sample"
                    assert meta["input_precision"] == check["input_precision"] == "collector3-f32-v1"
                    assert np.array_equal(side["t"], rec["t"] - result_data["match_start"])
                    field = f"e{eid}_" + h["layout"]["aliases"]["input_mask"]
                    assert np.array_equal(side["mask"][:-1], rec[field][1:].astype(int) & 1023)
                    assert check["samples"] == len(side["input_t"]) > 0
                    median = float(np.median(side["ms"]))
                assert median == r["policy_ms_median"]
                samples += check["samples"]
                controls += len(rec) - 1
                opponent = h["entity_ids"][1 - slot]
                final = {f["id"]: f["life_state"] for f in result_data["final"]}
                lost = Counter(k["id"] for k in result_data["kos"])
                margin = int(final[opponent] == 7) - int(final[eid] == 7)
                if margin == 0:
                    margin = lost[opponent] - lost[eid]
                outcome = "win" if margin > 0 else "loss" if margin < 0 else "draw"
                points = {"win": 1, "loss": 0, "draw": 0.5}[outcome]
                assert (outcome, points) == (r["outcome"], r["match_points"])
                match = dict(arm=arm, setup_id=r["setup_id"], policy_slot=slot, level=r["level"])
                if include_stocks:
                    assert (lost[opponent], lost[eid]) == (r["stocks_taken"], r["stocks_lost"])
                    match.update(stocks_taken=lost[opponent], stocks_lost=lost[eid],
                                 stock_margin=lost[opponent] - lost[eid])
                scores.append(
                    dict(**match, outcome=outcome, match_points=points, median_decision_ms=median)
                )
                if include_pickups:
                    pickups.extend(dict(**match, **row) for row in pickup_encounters(rec, h, slot))
        assert not expected
    assert len(scores) == 70 and set(map(key, scores)) == fixtures.keys()
    return scores, pickups, dict(sampled_inputs=samples, applied_controls=controls)


def main():
    schedule = read(HISTORY / "schedule.json")
    fixtures = {key(f): f for f in schedule}
    assert len(fixtures) == len(schedule) == 70
    assert Counter((f["opponent_level"], f["policy_slot"]) for f in schedule) == {
        (level, slot): 5 for level in LEVELS for slot in (0, 1)
    }
    prev = ROOT / "docs/figures/entity-20261124/matches.csv"
    with prev.open() as f:
        controls = [r for r in csv.DictReader(f) if r["arm"] in (FULL, BOT)]
    scores = [r for r in controls if r["arm"] == BOT]
    base = ROOT / "runs/entity-32-20261124"
    baseline = read(base / "config.json")
    full, pickups, audit = audit_run(base, FULL, fixtures, True)
    previous = {key(r): r for r in controls if r["arm"] == FULL}
    for r in full:
        old = previous[key(r)]
        assert r["outcome"] == old["outcome"] and r["match_points"] == float(old["match_points"])
    scores.extend(full)
    audits = {FULL: audit}
    training = {}
    models = [(FULL, base)]
    for mask in MASKS:
        config = read(HERE / (mask + ".json"))
        arm = config["arm"]
        folder = ROOT / "runs" / config["study"]
        proof = read(folder / "verified-checkpoint.json")
        receipt = read(folder / "complete.json")
        assert read(folder / "study.json") == config
        assert all(proof[k] == receipt[k] for k in ("step", "checkpoint", "sha256", "targets_seen"))
        assert proof["policy_source_sha256"] == config["policy_source_sha256"]
        assert (
            proof["variant"],
            proof["width"],
            proof["history"],
            proof["seed"],
            proof["input_ablation"],
        ) == ("entity", 256, 32, 101, mask)
        trained = read(folder / "config.json")
        assert trained["args"]["input_ablation"] == trained["model"]["input_ablation"] == mask
        assert trained["args"]["init"] is None and not trained["args"]["resume"]
        assert trained["args"]["seed"] == baseline["args"]["seed"] == 101
        assert {k: v for k, v in trained["model"].items() if k != "input_ablation"} == {
            k: v for k, v in baseline["model"].items() if k != "input_ablation"
        }
        for name in ("train_sha256", "val_sha256", "train_matches", "train_ticks", "evaluation_sha256"):
            assert trained["data"][name] == baseline["data"][name]
        rows, pickups_arm, audits[arm] = audit_run(folder, arm, fixtures, mask == "loose-weapons")
        scores.extend(rows)
        pickups.extend(pickups_arm)
        models.append((arm, folder))
    summaries, paired, maps = {}, {}, {}
    for arm in [BOT, *(name for name, _ in models)]:
        rows = [r for r in scores if r["arm"] == arm]
        assert len(rows) == 70 and set(map(key, rows)) == fixtures.keys()
        maps[arm] = {key(r): float(r["match_points"]) for r in rows}
        summaries[arm] = dict(
            outcomes=dict(Counter(r["outcome"] for r in rows)),
            points=sum(maps[arm].values()),
            by_level={
                level: sum(float(r["match_points"]) for r in rows if int(r["level"]) == level)
                for level in LEVELS
            },
        )
    for arm, folder in models:
        receipt = read(folder / "complete.json")
        training[arm] = {k: receipt[k] for k in ("step", "targets_seen", "checkpoint", "sha256")}
        training[arm]["median_decision_ms"] = float(
            np.median([r["median_decision_ms"] for r in scores if r["arm"] == arm])
        )
        if arm != FULL:
            paired[arm] = {ref: paired_scores(schedule, maps[arm], maps[ref]) for ref in (FULL, BOT)}
    tally = {}
    for arm in sorted({r["arm"] for r in pickups}):
        tally[arm] = {
            radius: {
                k: sum(r[k] for r in pickups if r["arm"] == arm and r["radius"] == radius)
                for k in ("encounters", "pickups", "unresolved", "censored")
            }
            for radius in RADII
        }
    # Give each matched game equal weight when both policies had an opportunity.
    matched_rates = {}
    for radius in RADII:
        rates = {
            arm: {
                key(r): r["pickups"] / r["encounters"]
                for r in pickups
                if r["arm"] == arm and r["radius"] == radius and r["encounters"]
            }
            for arm in tally
        }
        common = sorted(set.intersection(*(set(by_game) for by_game in rates.values())))
        matched_rates[radius] = {
            "fixtures": len(common),
            "mean_pickup_rates": {
                arm: float(np.mean([by_game[k] for k in common])) for arm, by_game in rates.items()
            },
        }
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "matches.csv", sorted(scores, key=lambda r: (r["arm"], key(r))))
    write_csv(OUT / "weapon-encounters.csv", sorted(pickups, key=lambda r: (r["arm"], key(r), r["radius"])))
    review = dict(
        results=summaries,
        paired=paired,
        training=training,
        verification=audits,
        weapon_encounters=tally,
        matched_weapon_encounters=matched_rates,
    )
    (OUT / "review.json").write_text(json.dumps(review, indent=2) + "\n")


if __name__ == "__main__":
    main()
