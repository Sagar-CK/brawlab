"""Build full-match position replays for the two median paired Hard examples selected at PPO 512."""

import base64
import csv
import gzip
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from brawl_lab.state_arena import score
from brawl_lab.state_fields import COLUMNS, EXTRA_COLUMNS, V3_COLUMNS
from brawl_lab.state_render import load

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/ppo-bots-20261128"
OUT = RUN / "representative-games"
LEVELS = {1: "Dummy", 3: "Weak", 4: "Easy", 5: "Medium", 6: "Hard", 7: "Extreme", 8: "Chosen"}
PHASES = {0: None, 32: "eval", 128: "eval128", 256: "eval256", 512: "eval512", 1024: "eval1024", 2048: "eval2048"}
NAMES = {"Pistol": "Blasters", "Fists": "Gauntlets", "RocketLance": "Rocket Lance", "Boots": "Battle Boots"}


def read(p):
    return json.loads(p.read_bytes())


def packed(a):
    return base64.b64encode(gzip.compress(np.asarray(a, dtype="<i4").tobytes(), mtime=0)).decode()


def select(rows):
    by = {(int(r["training_games"]), r["setup_id"], int(r["policy_slot"])): r for r in rows}
    gains = {}
    for level in LEVELS:
        ranking = []
        for (step, setup, slot), latest in by.items():
            if step != 512 or int(latest["level"]) != level:
                continue
            baseline = by[0, setup, slot]

            def net(r):
                return float(r["damage_dealt"]) - float(r["damage_taken"])

            ranking.append((net(latest) - net(baseline), setup, slot))
        if len(ranking) != 10:
            raise ValueError("expected ten frozen matchups per level")
        gains[level] = sorted(ranking)
    medians = {k: statistics.median(x[0] for x in v) for k, v in gains.items()}
    level = max(medians, key=medians.get)
    return by, level, medians, gains[level][4:6]


def sources(phase, key):
    if phase is None:
        paths = (ROOT / "runs/entity-32-20261124").glob("diagnostics/*/result.json")
    else:
        paths = RUN.glob(phase + "-*/diagnostics/*/result.json")
    found = []
    for p in paths:
        for row in read(p)["matches"]:
            if (row["setup_id"], row["policy_slot"]) == key:
                [source] = p.parent.glob("*/matches/" + row["file"])
                found.append(source)
    [source] = found
    return source


def render_data(source, fixture, expected, step, collisions):
    h, raw = load(source)
    verified = score(source)
    assert verified["complete"] and verified["benchmark_valid"] and verified["applied_match"] == 1
    assert h["config"]["entry"] == fixture and h["config"]["forced_seed"] == fixture["seed"]
    for k in ("damage_dealt", "damage_taken", "seconds", "stocks_taken", "stocks_lost", "match_points"):
        assert np.isclose(verified[k], float(expected[k]), rtol=1e-10, atol=1e-8)
    start = h["result"]["match_start"]
    raw = raw[raw["t"] >= start]
    assert np.array_equal(raw["t"] - start, np.arange(len(raw)) * 16)
    order = [fixture["policy_slot"], 1 - fixture["policy_slot"]]
    aliases = h["layout"]["aliases"]
    heroes = {ent["id"]: ent["hero"] for ent in h["entities"]}
    kos = [
        dict(tick=(ko["t"] - start) // 16, slot=order.index(h["entity_ids"].index(ko["id"])))
        for ko in h["result"]["kos"]
    ]
    columns = []
    gear = []
    first_contact = []
    for role, slot in enumerate(order):
        eid = h["entity_ids"][slot]

        def col(name):
            return raw["e" + str(eid) + "_" + name]

        def alias(k):
            return col(aliases[k])

        numbers = alias("damage").astype(float)
        inc = np.diff(numbers, prepend=numbers[0])
        inc = np.where(inc > 0, inc, 0)
        if np.any(inc):
            first_contact.append(int(np.flatnonzero(inc)[0]))
        total = np.cumsum(inc)
        assert np.isclose(total[-1], verified["damage_taken" if role == 0 else "damage_dealt"])
        stocks = np.full(len(raw), h["lives_setting"], dtype=int)
        for ko in kos:
            if ko["slot"] == role:
                stocks[max(0, ko["tick"]) :] -= 1
        flag = (col("present") != 0).astype(int)
        for bit, name, field in [
            (1, "in_move", COLUMNS),
            (2, "dodging", V3_COLUMNS),
            (3, "stun_state", COLUMNS),
            (4, "facing_left", EXTRA_COLUMNS),
        ]:
            b = col(field[name])
            flag |= ((b == 2) if name == "stun_state" else (b != 0)).astype(int) << bit
        held = col(EXTRA_COLUMNS["held_kind"])
        weapon_slot = col(EXTRA_COLUMNS["held_slot"])
        equipped = np.select(
            [(held == 1) & (weapon_slot == 1), (held == 1) & (weapon_slot == 2), held == 2, held == 0],
            [1, 2, 3, 0],
            4,
        )
        hero = heroes[eid]
        gear.append(
            [
                "Unarmed",
                *[NAMES.get(hero[k], hero[k]) for k in ("mBaseWeapon1", "mBaseWeapon2")],
                "Gadget",
                "",
            ]
        )
        columns.extend(
            [
                alias("x"),
                alias("y"),
                np.nan_to_num(numbers) * 100,
                total * 100,
                stocks,
                flag,
                alias("input_mask").astype(int) & 1023,
                equipped,
            ]
        )
    platform_ids = sorted({int(c["plat_id"]) for c in collisions if c.get("plat_id", -1) >= 0})
    for entity_id in platform_ids:
        present = np.zeros(len(raw), int)
        x = np.zeros(len(raw))
        y = np.zeros(len(raw))
        for j in range(h["layout"]["WORLD"]["K_PLAT"]):
            hits = (raw[f"pl{j}_present"] != 0) & (raw[f"pl{j}_plat_id"] == entity_id)
            present += hits
            x[hits] += raw[f"pl{j}_x"][hits]
            y[hits] += raw[f"pl{j}_y"][hits]
        columns.extend([present, x, y])
    values = np.rint(np.nan_to_num(np.column_stack(columns))).astype(np.int32)
    assert all(0 <= k["tick"] < len(raw) for k in kos)
    side = source.with_suffix(".policy.npz")
    with np.load(side) as f:
        meta = json.loads(str(f["meta"]))
        assert meta["sampling_seed"] == fixture["policy_rng_seed"]
        assert np.array_equal(
            f["mask"][:-1],
            (raw[f"e{h['entity_ids'][order[0]]}_{aliases['input_mask']}"][1:].astype(int) & 1023),
        )
        if step:
            assert (
                meta["behavior_sha256"]
                == read(RUN / f"round-{step // 8:02d}/complete.json")["checkpoint_sha256"]
            )
    trace = dict(
        ticks=len(raw),
        stride=values.shape[1],
        gear=gear,
        platform_ids=platform_ids,
        frames=packed(values),
        kos=kos,
        contact=min(first_contact) if first_contact else 0,
        points=verified["match_points"],
        dealt=verified["damage_dealt"],
        taken=verified["damage_taken"],
        stocks=[verified["stocks_taken"], verified["stocks_lost"]],
    )
    evidence = dict(
        source=str(source.relative_to(ROOT)),
        sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (source, source.with_suffix(".bin.z"), side)
        },
        **{k: v for k, v in trace.items() if k in ("ticks", "kos", "dealt", "taken", "stocks", "points")},
    )
    return trace, evidence


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "docs/figures/ppo-20261128/matches.csv").open() as f:
        rows = list(csv.DictReader(f))
    by, level, medians, examples = select(rows)
    schedule = read(ROOT / "experiments/history-32-20261124/schedule.json")
    assets = torch.load(RUN / "round-64/policy.pt", map_location="cpu", weights_only=True, mmap=True)[
        "assets"
    ]
    data = dict(
        level=LEVELS[level], stages=[], checkpoints=sorted({int(r["training_games"]) for r in rows})
    )
    proof = dict(
        selection_checkpoint=512,
        level=level,
        median_paired_net_gain={LEVELS[k]: v for k, v in medians.items()},
        examples=[],
    )
    for delta, setup, slot in examples:
        [fixture] = [r for r in schedule if (r["setup_id"], r["policy_slot"]) == (setup, slot)]
        geometry = assets["stages"][fixture["stage"].lower()]
        panels = {}
        receipts = {}
        for step in data["checkpoints"]:
            source = sources(PHASES[step], (setup, slot))
            panels[step], receipts[step] = render_data(
                source, fixture, by[step, setup, slot], step, geometry["collisions"]
            )
        names = fixture["legends"]
        data["stages"].append(
            dict(
                names=[names[slot].title(), names[1 - slot].title()],
                stage=read(source)["level"]["mDisplayName"],
                bounds=geometry["camera"],
                segments=[
                    [c["x1"], c["y1"], c["x2"], c["y2"], c.get("plat_id", -1), c["type"]]
                    for c in geometry["collisions"]
                ],
                games=panels,
            )
        )
        proof["examples"].append(dict(fixture=fixture, paired_net_gain=delta, checkpoints=receipts))
    markup = Path(__file__).with_name("qualitative_replay.html").read_text()
    (OUT / "games.html").write_text(
        markup.replace("__MATCH_DATA__", json.dumps(data, separators=(",", ":")))
    )
    (OUT / "selection.json").write_text(json.dumps(proof, indent=2) + "\n")


if __name__ == "__main__":
    main()
