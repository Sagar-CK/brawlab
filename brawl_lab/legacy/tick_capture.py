"""Capture a paused replay one simulation tick per frame, labelled with both players' inputs.

One F6 press with a 40 ms hold and 60 ms gap advanced exactly 625 ticks per 10 replay seconds in
two runs (runs/replay-step-003). Replay input timestamps are multiples of 16 ms, so tick = ms / 16.
The viewer's clock runs ahead of simulation time: in Small Brawlhaven, frame motion matched the
state recorder's true movement best 31 ticks (about 0.5 s) earlier than the clock implied. The
capture applies CLOCK_OFFSET_TICKS; whether it is the same for every replay is still unverified.

Usage: python -m brawl_lab.tick_capture OUT DECODED_JSON TICKS [--hide-ui-pid PID]
The replay must be open, paused, with its toolbar visible.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import re
import subprocess
import time
from pathlib import Path

from .replay_capture import ReplayBackend

HOLD_MS, GAP_MS, TICK_MS = 40, 60, 16
CLOCK_OFFSET_TICKS = -31  # simulation tick = clock-derived tick - 31 (measured on one replay)
KEY_HELPER = Path(__file__).resolve().parents[1] / "data/route1-tools/key"


def clock_seconds(response):
    for text in response.get("replay_ui_text", []):
        match = re.search(r"(\d\d):(\d\d)\s*/", text)
        if match:
            return int(match.group(1)) * 60 + int(match.group(2))
    return None


def input_lookup(decoded_path):
    """Return a function giving each entity's held input mask at a tick."""
    replay = json.loads(Path(decoded_path).read_text())
    replay = replay.get("replay", replay)
    names = {str(e["entityId"]): e["name"] for e in replay["gameData"]["entities"]}
    events = {k: sorted((e["timestampRaw"], e["inputMask"]) for e in v) for k, v in replay["inputs"].items()}
    times = {k: [t for t, _ in v] for k, v in events.items()}

    def at(tick):
        ms, held = tick * TICK_MS, {}
        for entity, series in events.items():
            i = bisect.bisect_right(times[entity], ms) - 1
            held[entity] = series[i][1] if i >= 0 else None
        return held
    return at, names


class Session:
    """Replay transport that reconnects after focus loss without losing the tick count."""

    def __init__(self, out):
        self.out, self.count, self.backend = out, 0, None
        self.connect()

    def connect(self):
        if self.backend:
            self.backend.close()
            time.sleep(1.0)
        self.count += 1
        self.backend = ReplayBackend(self.out / f"session-{self.count:02d}", live_approved=True, width=1280, activate=True)

    def step(self):
        for _ in range(30):
            try:
                return self.backend.frame_step(1, "forward", HOLD_MS, GAP_MS)
            except RuntimeError as error:
                if "lost focus" not in str(error):
                    raise
                self.connect()  # The native process checks focus before each press, so none was sent.
        raise RuntimeError("Gave up after repeated focus loss")


def anchor(session):
    """Step until the clock changes to a new second and stays there; return the tick shown then."""
    last, candidate, presses = None, None, 0
    while presses < 200:
        seconds = clock_seconds(session.step())
        presses += 1
        if seconds is None:
            continue
        if candidate and seconds == candidate[1]:
            # The flip happened on the candidate press; one more press has been made since.
            clock_tick = math.ceil(candidate[1] * 1000 / TICK_MS) + (presses - candidate[0])
            return clock_tick + CLOCK_OFFSET_TICKS, candidate[1]
        candidate = (presses, seconds) if last is not None and seconds == last + 1 else None
        last = seconds
    raise RuntimeError("No stable clock change found; is the toolbar visible?")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("decoded", type=Path)
    parser.add_argument("ticks", type=int)
    parser.add_argument("--hide-ui-pid", type=int, help="Press Z in this game process after anchoring")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    inputs_at, names = input_lookup(args.decoded)
    session = Session(args.out)
    log = (args.out / "ticks.jsonl").open("w")
    try:
        tick, second = anchor(session)
        meta = {"anchor_second": second, "anchor_tick": tick, "tick_ms": TICK_MS, "hold_ms": HOLD_MS,
                "gap_ms": GAP_MS, "entities": names, "decoded": str(args.decoded),
                "clock_offset_ticks": CLOCK_OFFSET_TICKS,
                "anchor_note": "simulation tick from viewer clock with a 31-tick correction measured on one replay"}
        log.write(json.dumps({"meta": meta}) + "\n")
        print(json.dumps(meta), flush=True)
        if args.hide_ui_pid:
            subprocess.run([str(KEY_HELPER), str(args.hide_ui_pid), "6", "60", "1"], check=True)  # Z
            time.sleep(0.5)
        for i in range(args.ticks):
            response = session.step()
            tick += 1
            log.write(json.dumps({"tick": tick, "time_ms": tick * TICK_MS, "frame": response["path"],
                                  "inputs": inputs_at(tick)}) + "\n")
            if i % 250 == 0:
                log.flush()
                print(f"captured {i + 1}/{args.ticks} (tick {tick})", flush=True)
    finally:
        log.close()
        session.backend.close()


if __name__ == "__main__":
    main()
