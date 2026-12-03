"""Validate recorder sessions and export measured, variable-duration transitions.

Only standard-library dependencies. Capture midpoints are estimates, not engine
timestamps. Short keyboard transitions between polls may be absent.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Invalid {name}: {value!r}")
    return float(value)


def load_session(root: str | Path):
    root = Path(root).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported session schema")
    if manifest.get("source") != "real_brawlhalla_macos":
        raise ValueError("Expected real Brawlhalla provenance")
    allowed = set(manifest["recorded_keys"])
    frames, key_states = [], []
    for line in (root / "events.jsonl").read_text().splitlines():
        event = json.loads(line)
        if event["kind"] == "frame":
            start = number(event["capture_request_s"], "capture start")
            end = number(event["capture_complete_s"], "capture end")
            if end < start:
                raise ValueError("Capture ends before it starts")
            image = (root / event["path"]).resolve()
            if not image.is_relative_to(root / "frames"):
                raise ValueError("Frame path escapes the session frames directory")
            if not image.is_file() or image.stat().st_size < 4:
                raise ValueError(f"Missing or empty image: {image}")
            data = image.read_bytes()
            if not (data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9")):
                raise ValueError(f"Not a JPEG file: {image}")
            event["midpoint_s"] = (start + end) / 2
            frames.append(event)
        elif event["kind"] == "key_state":
            number(event["monotonic_s"], "input time")
            if event.get("source") != "polled_keyboard" or not set(event["keys"]).issubset(allowed):
                raise ValueError("Unexpected input provenance or unconfigured control key")
            key_states.append(event)
        else:
            raise ValueError(f"Unknown event kind: {event['kind']}")
    frames.sort(key=lambda event: event["index"])
    key_states.sort(key=lambda event: event["monotonic_s"])
    if len(frames) < 2:
        raise ValueError("Need at least two captured frames")
    if [f["index"] for f in frames] != list(range(len(frames))):
        raise ValueError("Frame indices are missing or duplicated")
    if any(b["midpoint_s"] <= a["midpoint_s"] for a, b in zip(frames, frames[1:])):
        raise ValueError("Frame timestamps are not strictly increasing")
    if not key_states or key_states[0]["monotonic_s"] > frames[0]["midpoint_s"]:
        raise ValueError("Initial keyboard state is unknown")
    return manifest, frames, key_states


def transitions(frames, key_states):
    key_index = 0
    held = []
    for first, second in zip(frames, frames[1:]):
        start, end = first["midpoint_s"], second["midpoint_s"]
        while key_index < len(key_states) and key_states[key_index]["monotonic_s"] <= start:
            held = key_states[key_index]["keys"]
            key_index += 1
        cursor, segments = start, []
        while key_index < len(key_states) and key_states[key_index]["monotonic_s"] < end:
            event = key_states[key_index]
            boundary = event["monotonic_s"]
            if boundary > cursor:
                segments.append({"offset_s": cursor - start, "duration_s": boundary - cursor, "keys": held})
            held = event["keys"]
            cursor = boundary
            key_index += 1
        if end > cursor:
            segments.append({"offset_s": cursor - start, "duration_s": end - cursor, "keys": held})
        yield {"observation": first["path"], "next_observation": second["path"],
               "estimated_dt_s": end - start, "keyboard_segments": segments,
               "capture_intervals_s": [[first["capture_request_s"], first["capture_complete_s"]],
                                       [second["capture_request_s"], second["capture_complete_s"]]],
               "timestamp_basis": "capture_midpoint_estimate", "opponent_action": None,
               "reward": None, "terminated": None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--export", type=Path, help="New JSONL file, never overwritten")
    args = parser.parse_args()
    manifest, frames, keys = load_session(args.session)
    count = len(frames) - 1
    if args.export:
        with args.export.open("x") as file:
            for row in transitions(frames, keys):
                file.write(json.dumps(row) + "\n")
    print(json.dumps({"ok": True, "frames": len(frames), "transitions": count,
                      "source": manifest["source"], "exact_simulation_ticks": False}))


if __name__ == "__main__":
    main()
