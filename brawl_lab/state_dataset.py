"""Turn a state-recorder log into a per-tick dataset and check it against its replay.

The recorder (data/game-mod, private and offline) writes one line per 16 ms simulation step.
Field meanings for game build b4352ef2 (11.00) come from data/game-mod/NOTES.md and
runs/state-validate/smallbrawlhaven-001.json:

- position x, y: protected slots 4 and 5 (verified through the game's -writestats writer)
- velocity x, y: slots 0 and 1 (likely; y correlates 0.85-0.93 with position change)
- damage: "d" (verified); life state: "st" (7 = eliminated, 3 seen at each KO)
- held input mask: input-capture sub-object index 11 (matched the replay's inputs on every tick)

Usage: python -m brawl_lab.state_dataset STATE.jsonl MATCH.replay OUT.npz
"""
from __future__ import annotations

import argparse
import bisect
import json
from pathlib import Path

import numpy as np

from .replay_format import parse

TICK_MS = 16
SLOT_X, SLOT_Y, SLOT_VX, SLOT_VY = 4, 5, 0, 1
INPUT_SUB, INPUT_INDEX = "_-j28", 11


def number(value):
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    return np.nan


def read_log(path):
    header, ticks = None, []
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if "t" in row and "p" in row:
                ticks.append(row)
            elif "replay_name" in row:
                header = row
    if header is None or not ticks:
        raise ValueError(f"{path} has no header or no ticks")
    return header, ticks


def build(state_path, replay_path):
    header, ticks = read_log(state_path)
    replay = parse(Path(replay_path).read_bytes())
    if replay["results"][0]["lengthRaw"] != header["replay_len"]:
        raise ValueError("The log and the replay have different lengths; wrong replay file?")
    entities = sorted(int(e) for e in replay["inputs"])
    names = {e["entityId"]: e["name"] for e in replay["gameData"]["entities"]}
    lives = replay["gameData"]["settings"]["startingLives"]
    kos = {e: sorted(k["timestampRaw"] for k in replay["knockoutFaces"] if k["entityId"] == e) for e in entities}
    events = {e: sorted((x["timestampRaw"], x["inputMask"]) for x in replay["inputs"][str(e)]) for e in entities}

    t = np.array([row["t"] for row in ticks], dtype=np.int64)
    if not np.all(np.diff(t) == TICK_MS):
        raise ValueError("Simulation times are not consecutive 16 ms steps")
    fields = ["x", "y", "vx", "vy", "damage", "life_state", "input_mask", "replay_input_mask", "stocks"]
    data = np.full((len(ticks), len(entities), len(fields)), np.nan)
    raw = None
    for i, row in enumerate(ticks):
        players = {p["id"]: p for p in row["p"]}
        raw_row = []
        for j, entity in enumerate(entities):
            p = players.get(entity)
            held = events[entity][bisect.bisect_right([e[0] for e in events[entity]], row["t"]) - 1][1]
            stocks = lives - bisect.bisect_right(kos[entity], row["t"])
            if p is None:
                data[i, j, 7:9] = held, stocks
                raw_row.append([])
                continue
            s = p["s"]
            data[i, j] = [number(s[SLOT_X]), number(s[SLOT_Y]), number(s[SLOT_VX]), number(s[SLOT_VY]),
                          number(p["d"]), number(p["st"]), number(p["sub"][INPUT_SUB][INPUT_INDEX]), held, stocks]
            raw_row.append([number(v) for v in p["raw"]] + [number(v) for v in p["s"]] + [number(v) for v in p["b"]])
        if raw is None:
            width = max(len(r) for r in raw_row)
            raw = np.full((len(ticks), len(entities), width), np.nan, dtype=np.float32)
        for j, values in enumerate(raw_row):
            raw[i, j, :len(values)] = values
    recorded, decoded = data[..., 6], data[..., 7]
    known = ~np.isnan(recorded)
    report = {
        "replay_name": header["replay_name"], "ticks": len(ticks), "first_ms": int(t[0]), "last_ms": int(t[-1]),
        "entities": {str(e): names.get(e) for e in entities}, "starting_lives": lives,
        "input_match_fraction": float((recorded[known] == decoded[known]).mean()),
        "ko_ms": {str(e): kos[e] for e in entities},
    }
    return t, np.array(fields), data, raw, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("state", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; choose a new name")
    t, fields, data, raw, report = build(args.state, args.replay)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, t_ms=t, fields=fields, state=data, raw=raw, report=json.dumps(report))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
