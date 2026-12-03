"""Convert private collector matches (data/game-mod, offline and sandboxed) into per-match .npz files.

Collector output: ~/BrawlLabState/collector/<instance>/matches/<id>.json (header) + <id>.bin.z (zlib ticks).
Each .npz has the same layout as brawl_lab.state_dataset, so state_policy and state_manifest read both:
  t_ms   match-relative simulation time, 16 ms steps
  fields x, y, vx, vy, damage, life_state, input_mask, replay_input_mask, stocks
  state  [T, 2, 9] float32; raw [T, 2, R] float32 with raw_fields names (deterministic columns only)
  report JSON: legends, bot difficulties, stage, seed, KOs, winners, source files, format
Format 3 (collector builds "brawl-lab-collector-3", October 26, 2026) adds the world block (data/game-mod/NOTES.md,
"Items, powers, platforms (v3)"), each array float32 with a leading "present" channel and its field-name list:
  items [T, 8, F] (item_fields), powers [T, 2, 4, F] (power_fields, per fighter in entity order), platforms
  [T, 10, F] (platform_fields), spawner [T, F] (spawner_fields), item_count [T], power_count [T, 2].
  Absolute game times (uid, created, armed_at, exploded_at, picked_at, *_last, *_next) are made match-relative like
  t_ms; 0 and negative sentinels (-1 no rule, -2 at the cap, -3 cap not set) are kept as they are.
Format 2 files (older builds) have none of these.
Partial matches (stopped or cut off) are skipped. Existing outputs are never overwritten.

Usage: python -m brawl_lab.collector_dataset ~/BrawlLabState/collector data/state/collector [--workers 4]
"""
from __future__ import annotations

import argparse
import bisect
import json
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

CODES = {"1": "<f8", "2": "<i4", "3": "<u4", "4": "u1"}
FIELDS = ["x", "y", "vx", "vy", "damage", "life_state", "input_mask", "replay_input_mask", "stocks"]


def record_dtype(header):
    layout = header["layout"]
    columns = [("t", "<i4")]
    for entity in header["entity_ids"]:
        p = f"e{entity}_"
        columns.append((p + "present", "u1"))
        columns += [(p + "S:" + n, "<f8") for n in layout["SLOTS"]]
        columns += [(p + "B:" + n, "u1") for n in layout["BOOLS"]]
        for group, key in (("E", "EFIELDS"), ("I", "IFIELDS"), ("C", "CFIELDS")):
            columns += [(p + group + ":" + n, CODES[str(layout["types"][group][n])]) for n in layout[key]]
        columns += [(p + "X:" + n, "<f8") for n in layout.get("XFIELDS", [])]  # derived columns (newer builds)
    world = layout.get("WORLD")  # v3 builds: items, active powers per fighter, moving platforms, spawner and clock
    if world:
        columns.append(("w_n_items", "u1"))
        for k in range(world["K_ITEMS"]):
            columns.append((f"it{k}_present", "u1"))
            columns += [(f"it{k}_{n}", "<f8") for n in world["ITEM_FIELDS"]]
        for entity in header["entity_ids"]:
            columns.append((f"e{entity}_n_powers", "u1"))
            for k in range(world["K_POW"]):
                columns.append((f"e{entity}_pw{k}_present", "u1"))
                columns += [(f"e{entity}_pw{k}_{n}", "<f8") for n in world["POW_FIELDS"]]
        columns.append(("w_n_platforms", "u1"))
        for k in range(world["K_PLAT"]):
            columns.append((f"pl{k}_present", "u1"))
            columns += [(f"pl{k}_{n}", "<f8") for n in world["PLAT_FIELDS"]]
        columns += [("sp_" + n, "<f8") for n in world["SPAWN_FIELDS"]]
    return np.dtype(columns)


def convert(json_path, out_dir, slim=False, build_prefix=None, diagnostic_benchmark=False):
    out = Path(out_dir) / (Path(json_path).name[:-len(".json")] + ".npz")
    if out.exists():  # checked before reading anything, so a pass over tens of thousands of matches stays cheap
        return str(out), "exists"
    try:
        if build_prefix and not str(json.loads(Path(json_path).read_text()).get("version", "")).startswith(build_prefix):
            return None, "other_build"
        return _convert(Path(json_path), out_dir, slim, diagnostic_benchmark)
    except (OSError, zlib.error, ValueError, KeyError) as error:  # e.g. a match still being written
        return None, f"error: {type(error).__name__}"


def _convert(json_path, out_dir, slim=False, diagnostic_benchmark=False):
    header = json.loads(json_path.read_text())
    result = header["result"]
    # Complete = game over, or a fighter eliminated (native copies often end complete games via "external_teardown").
    complete = result.get("reason") == "game_over" or any(f.get("life_state") == 7 for f in result.get("final", []))
    if diagnostic_benchmark:
        from .state_benchmark import validate_header, termination_errors
        if validate_header(header) or termination_errors(header):
            return None, "invalid_benchmark"
        complete = True
    if not complete or not header["ticks"]["n"] or header["ticks"].get("gaps"):
        return None, "skipped"
    out = Path(out_dir) / (json_path.name[:-len(".json")] + ".npz")
    if out.exists():
        return str(out), "exists"
    blob = zlib.decompress(json_path.with_name(json_path.name[:-len(".json")] + ".bin.z").read_bytes())
    dtype = record_dtype(header)
    rec = np.frombuffer(blob, dtype=dtype)
    start = result["match_start"]
    keep = rec["t"] >= start
    rec = rec[keep]
    t = rec["t"].astype(np.int64) - start
    if diagnostic_benchmark and (not len(t) or t[0] != 0 or int(rec["t"][-1]) != header["ticks"]["last_t"] or len(t) != header["ticks"]["n"]):
        return None, "invalid_benchmark_ticks"
    aliases = header["layout"]["aliases"]
    entities = header["entity_ids"]
    lives = header.get("lives_setting") or 3
    raw_names = [n[len("e1_"):] for n in dtype.names if n.startswith("e1_") and n != "e1_present"]
    raw_names = [n for n in raw_names if n not in aliases.values()]
    if slim:  # only the columns the policy inputs use (brawl_lab.state_fields), about a third of the size
        from .state_fields import COLUMNS, EXTRA_COLUMNS, V3_COLUMNS
        keep = set(COLUMNS.values()) | set(EXTRA_COLUMNS.values()) | set(V3_COLUMNS.values())
        raw_names = [n for n in raw_names if n in keep]
    state = np.full((len(t), len(entities), len(FIELDS)), np.nan, dtype=np.float32)
    raw = np.full((len(t), len(entities), len(raw_names)), np.nan, dtype=np.float32)
    for j, entity in enumerate(entities):
        p = f"e{entity}_"
        present = rec[p + "present"].astype(bool)
        kos = sorted(k["t"] - start for k in result.get("kos", []) if k["id"] == entity)
        stocks = lives - np.array([bisect.bisect_right(kos, v) for v in t])
        mask = rec[p + aliases["input_mask"]].astype(np.float32)
        cols = [rec[p + aliases[n]].astype(np.float32) for n in ("x", "y", "vx", "vy", "damage", "life_state")]
        state[:, j] = np.stack(cols + [mask, mask, stocks.astype(np.float32)], axis=-1)
        raw[:, j] = np.stack([rec[p + n].astype(np.float32) for n in raw_names], axis=-1)
        state[~present, j, :7] = np.nan
        raw[~present, j] = np.nan
    if not np.all(np.diff(t) == 16):
        return None, "irregular"
    world = world_arrays(header, rec, start)
    report = {
        "source": str(json_path), "instance": header.get("instance"), "match": header.get("match"),
        "entities": {str(e["id"]): e["hero"].get("mDisplayName") for e in header["entities"]},
        "difficulty": {str(e["id"]): e.get("bot_difficulty") for e in header["entities"]},
        "stage": header["level"].get("mDisplayName"), "seed": header.get("seed"), "lives": lives,
        "winners": result.get("winners"), "ko_ms": [(k["id"], k["t"] - start, k["st"]) for k in result.get("kos", [])],
        "ticks": int(len(t)), "real_ms": header["ticks"].get("real_ms"), "build": header.get("version"),
        "format": 3 if world else 2,
    }
    if world:
        w = header.get("world", {})
        report.update(item_names=w.get("item_names"), power_names=w.get("power_names"), spawn_rules=w.get("spawn_rules"),
                      level_rects=w.get("level_rects"), mode_duration_s=header.get("mode_duration_s"))
    if diagnostic_benchmark:
        report.update(diagnostic_only=True, termination_reason=result.get("reason"), winners=None)
    np.savez_compressed(out, t_ms=t, fields=np.array(FIELDS), state=state, raw=raw,
                        raw_fields=np.array(raw_names), report=json.dumps(report), format=3 if world else 2, **world)
    return str(out), "converted"


TIME_FIELDS = {"uid", "created", "armed_at", "exploded_at", "picked_at", "weapon_last", "weapon_next", "gadget_last",
               "gadget_next"}


def world_arrays(header, rec, start, *, dtype=np.float32):
    """Format-3 arrays; float64 is available for raw/live diagnostic reconstruction."""
    layout = header["layout"].get("WORLD")
    if not layout:
        return {}

    def block(prefix_of, fields):
        cols = [rec[prefix_of + "present"].astype(dtype)]
        for f in fields:
            v = rec[prefix_of + f].astype(np.float64)
            if f in TIME_FIELDS:
                v = np.where(v > 0, v - start, v)
            cols.append(v.astype(dtype))
        return np.stack(cols, axis=-1)

    items = np.stack([block(f"it{k}_", layout["ITEM_FIELDS"]) for k in range(layout["K_ITEMS"])], axis=1)
    powers = np.stack([np.stack([block(f"e{e}_pw{k}_", layout["POW_FIELDS"]) for k in range(layout["K_POW"])], axis=1)
                       for e in header["entity_ids"]], axis=1)
    platforms = np.stack([block(f"pl{k}_", layout["PLAT_FIELDS"]) for k in range(layout["K_PLAT"])], axis=1)
    spawner = np.stack([np.where((v := rec["sp_" + f].astype(np.float64)) > 0, v - start, v) if f in TIME_FIELDS else
                        rec["sp_" + f].astype(np.float64) for f in layout["SPAWN_FIELDS"]], axis=-1).astype(dtype)
    return {"items": items, "item_fields": np.array(["present"] + layout["ITEM_FIELDS"]),
            "powers": powers, "power_fields": np.array(["present"] + layout["POW_FIELDS"]),
            "platforms": platforms, "platform_fields": np.array(["present"] + layout["PLAT_FIELDS"]),
            "spawner": spawner, "spawner_fields": np.array(layout["SPAWN_FIELDS"]),
            "item_count": rec["w_n_items"].astype(np.uint8),
            "power_count": np.stack([rec[f"e{e}_n_powers"] for e in header["entity_ids"]], axis=1).astype(np.uint8)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--slim", action="store_true", help="Keep only the state_fields columns in new .npz files")
    parser.add_argument("--build-prefix", help="Only matches whose header version starts with this (brawl-lab-collector-3)")
    parser.add_argument("--delete-raw", type=float, metavar="KEEP_PERCENT",
                        help="After a verified conversion, delete the raw .bin.z log: always when the .npz has every "
                             "column, else except for this percent of matches (by file-name hash). Headers are kept.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    headers = sorted(args.root.expanduser().glob("*/matches/*.json"))
    counts = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for _, status in pool.map(convert, headers, [args.out] * len(headers), [args.slim] * len(headers),
                                  [args.build_prefix] * len(headers)):
            counts[status] = counts.get(status, 0) + 1
    if args.delete_raw is not None:
        counts["raw_deleted"] = delete_raw(headers, args.out, args.delete_raw)
    print(json.dumps({"headers": len(headers), **counts}))


def delete_raw(headers, out_dir, keep_percent):
    """Delete raw logs whose conversion is verified (the .npz opens and has the full tick count)."""
    import hashlib
    deleted = 0
    for header in headers:
        raw = header.with_name(header.name[:-len(".json")] + ".bin.z")
        npz = Path(out_dir) / (header.name[:-len(".json")] + ".npz")
        if not raw.exists() or not npz.exists():
            continue
        try:
            with np.load(npz, allow_pickle=False) as z:
                ok = len(z["t_ms"]) > 0 and z["state"].shape[0] == len(z["t_ms"])
                full = z["raw"].shape[-1] > 100
        except Exception:  # unreadable or half-written: keep the raw log
            continue
        sample = int(hashlib.sha1(header.name.encode()).hexdigest(), 16) % 100 < keep_percent
        if ok and (full or not sample):
            raw.unlink()
            deleted += 1
    return deleted


if __name__ == "__main__":
    main()
