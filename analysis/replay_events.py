"""Read the attack, pickup and low-damage KO counts in each archived fighter view."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import cache, lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from analysis.replay_demonstrations import compressed_csv
from brawl_lab.collector_dataset import TIME_FIELDS, record_dtype
from brawl_lab.fight_events import TYPES, attack_starts, attack_type, weapon_visits
from brawl_lab.state_fields import COLUMNS, EXTRA_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/results/replay-metrics"
ATTACK_TYPES = (*TYPES.values(), "other")
ITEM_FIELDS = ("present", "item_id", "state", "x", "y", "uid", "created")
TABLES = {
    "study": "games",
    "historical": "historical-games",
    "teacher": "demonstrations",
}


def counts(game, names, slot, low_damage):
    result = dict(
        slot=slot,
        self_destructs=low_damage,
        **dict.fromkeys(ATTACK_TYPES),
        weapon_visits=None,
        weapon_pickups=None,
    )
    if names is not None and game.in_move is not None and game.move_id is not None:
        ids, totals = np.unique(
            game.move_id[attack_starts(game), 0].astype(int), return_counts=True
        )
        moves = Counter()
        for i, n in zip(ids, totals):
            moves[attack_type(names.get(str(i)))] += int(n)
        result.update({k: moves[k] for k in ATTACK_TYPES})
    if game.item is not None and game.held_kind is not None:
        result["weapon_visits"], result["weapon_pickups"] = weapon_visits(game)
    return result


@lru_cache(maxsize=12)
def batch(source):
    obj = json.loads(source.read_bytes())
    if isinstance(obj, list):
        return {
            g["file"]: (
                source.parent / "batches" / g["batch"] / "matches" / g["file"],
                g,
            )
            for g in obj
        }
    paths = {
        p.name: p
        for pattern in ("*/matches/*.json", "matches/*.json")
        for p in source.parent.glob(pattern)
    }
    return {
        g["file"]: (paths.get(g["file"]), g)
        for g in obj["matches"]
        if isinstance(g, dict) and "file" in g
    }


def game_counts(root, row):
    path, scored = batch(root / "runs" / row["source"])[row["recording"]]
    h = json.loads(path.read_bytes())
    slot = int(
        (h["config"].get("entry") or {}).get(
            "policy_slot", (h.get("policy") or {}).get("entity_index", 0)
        )
    )
    if (row["slot"] and slot != int(row["slot"])) or int(row["stocks_lost"]) != scored[
        "stocks_lost"
    ]:
        raise ValueError(f"Fighter identity: {path}")
    sd = scored["self_destructs"]
    if not 0 <= sd <= int(row["stocks_lost"]):
        raise ValueError(f"Invalid low-damage KO count: {path}")
    world = h["layout"].get("WORLD")
    names = (h.get("world") or {}).get("power_names")
    g = SimpleNamespace(item=None, held_kind=None, in_move=None, move_id=None)
    if world or names:
        dtype = record_dtype(h)
        rec = np.frombuffer(
            zlib.decompress(path.with_suffix(".bin.z").read_bytes()), dtype=dtype
        )
        start = h["result"]["match_start"]
        rec = rec[np.searchsorted(rec["t"], start) :]
        ids = [h["entity_ids"][i] for i in (slot, 1 - slot)]

        def field(key):
            return np.column_stack([rec[f"e{i}_{key}"] for i in ids]).astype(np.float32)

        present = field("present").astype(bool)
        alias = h["layout"]["aliases"]
        g.alive = present & (field(alias["life_state"]) == 0)
        g.mask = np.where(present, field(alias["input_mask"]), 0).astype(int) & 1023
        for attr, key in (
            ("in_move", COLUMNS["in_move"]),
            ("move_id", COLUMNS["move_id"]),
            ("held_kind", EXTRA_COLUMNS["held_kind"]),
        ):
            if f"e{ids[0]}_{key}" in dtype.names:
                setattr(g, attr, np.where(present, field(key), 0))
        if world and set(ITEM_FIELDS[1:]) <= set(world["ITEM_FIELDS"]):
            g.x = np.where(present, field(alias["x"]), np.nan)
            g.y = np.where(present, field(alias["y"]), np.nan)

            @cache
            def item(name):
                a = np.column_stack(
                    [rec[f"it{k}_{name}"] for k in range(world["K_ITEMS"])]
                )
                if name in TIME_FIELDS:
                    a = np.where(a > 0, a - start, a)
                return a.astype(np.float32)

            g.item = item
    return dict(recording=row["recording"], **counts(g, names, slot, sd))


def teacher_counts(root, rows):
    first = rows[0]
    raw = (root / "data/state/collector-v3" / first["recording"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != first["sha256"]:
        raise ValueError(f"Recording checksum: {first['recording']}")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        state, cols = z["state"], list(z["fields"])
        raw_fields, raw_state = list(z["raw_fields"]), z["raw"]
        report, ticks = json.loads(str(z["report"])), z["t_ms"]
        items, item_names = (
            (z["items"], list(z["item_fields"])) if "items" in z else (None, [])
        )
    ids = sorted(map(int, report["entities"]))
    result = []
    for row in rows:
        slot = int(row["policy_slot"])
        order = [slot, 1 - slot]

        def field(name, order=order):
            return state[:, order, cols.index(name)]

        g = SimpleNamespace(item=None, held_kind=None, in_move=None, move_id=None)
        g.x, g.y = field("x"), field("y")
        g.alive = np.isfinite(g.x) & (field("life_state") == 0)
        g.mask = np.nan_to_num(field("input_mask")).astype(int) & 1023
        for attr, key in (
            ("in_move", COLUMNS["in_move"]),
            ("move_id", COLUMNS["move_id"]),
            ("held_kind", EXTRA_COLUMNS["held_kind"]),
        ):
            if key in raw_fields:
                setattr(
                    g, attr, np.nan_to_num(raw_state[:, order, raw_fields.index(key)])
                )
        if set(ITEM_FIELDS) <= set(item_names):
            g.item = lambda name: items[..., item_names.index(name)]
        kos = [ko[1] for ko in report["ko_ms"] if int(ko[0]) == ids[slot]]
        if len(kos) != int(row["stocks_lost"]):
            raise ValueError(f"Stock count: {row['recording']}")
        damage = field("damage")[:, 0]
        before = damage[np.maximum(0, np.searchsorted(ticks, np.array(kos) - 32) - 1)]
        sd = int((before < 50).sum()) if np.isfinite(before).all() else None
        result.append(
            dict(
                recording=row["recording"],
                **counts(g, report.get("power_names"), slot, sd),
            )
        )
    return result


def chunk(job):
    root, corpus, records, cache = job
    if not cache.exists():
        if corpus == "teacher":
            rows = [row for views in records for row in teacher_counts(root, views)]
        else:
            rows = [game_counts(root, views[0]) for views in records]
        tmp = cache.with_suffix(".tmp")
        compressed_csv(tmp, rows)
        tmp.replace(cache)
    return cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=TABLES)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--cache",
        type=Path,
        required=True,
        help="Scratch directory for resumable batches",
    )
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    source = args.out / (TABLES[args.corpus] + ".csv.gz")
    fingerprint = hashlib.sha256()
    for file in (source, Path(__file__), ROOT / "brawl_lab/fight_events.py"):
        fingerprint.update(file.read_bytes())
    cache = args.cache / fingerprint.hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    grouped = defaultdict(list)
    with gzip.open(source, "rt") as f:
        for row in csv.DictReader(f):
            grouped[row["recording"]].append(row)
    records = list(grouped.values())
    jobs = [
        (args.archive_root, args.corpus, records[i : i + 32], cache / f"{i:06}.csv.gz")
        for i in range(0, len(records), 32)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        paths = list(pool.map(chunk, jobs))

    def rows():
        for path in paths:
            with gzip.open(path, "rt") as f:
                yield from csv.DictReader(f)

    target = args.out / f"{args.corpus}-events.csv.gz"
    tmp = target.with_suffix(".tmp")
    compressed_csv(tmp, rows())
    tmp.replace(target)
    print(f"{target.name}: {len(records):,} recordings")


if __name__ == "__main__":
    main()
