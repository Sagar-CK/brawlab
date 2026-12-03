"""Validate observation-only sessions and export unlabeled visual transitions.

No-op is an observed action. Missing inputs remain null, including for bots.
Capture midpoint timestamps are estimates, not simulation frame timestamps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from PIL import Image


def load_video(root):
    root = Path(root).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("schema_version") != 1 or manifest.get("source") != "real_brawlhalla_macos_video":
        raise ValueError("Expected an observation-only Brawlhalla session")
    if manifest.get("input_source") != "unobserved" or manifest.get("recorded_keys") != []:
        raise ValueError("Video sessions must not claim observed controls")
    summary = json.loads((root / "summary.json").read_text())
    if not summary.get("ok") or summary.get("reason") != "duration_reached":
        raise ValueError("Incomplete capture; retain raw frames but do not export as a completed session")
    rows = []
    dimensions = None
    for line in (root / "events.jsonl").read_text().splitlines():
        event = json.loads(line)
        if event.get("kind") != "frame" or event.get("index") != len(rows):
            raise ValueError("Unexpected event or discontinuous frame indices")
        start, end = event["capture_request_s"], event["capture_complete_s"]
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in (start, end)) or end < start:
            raise ValueError("Invalid capture interval")
        path = (root / event["path"]).resolve()
        if not path.is_relative_to(root / "frames"):
            raise ValueError("Image path escapes the frames directory")
        with Image.open(path) as im:
            im.verify()
            size = im.size
        if size != (event["width"], event["height"]) or (dimensions and size != dimensions):
            raise ValueError("Capture dimensions changed or disagree with metadata")
        dimensions = size
        event["midpoint_s"] = (start + end) / 2
        event["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        if rows and event["midpoint_s"] <= rows[-1]["midpoint_s"]:
            raise ValueError("Capture times must increase")
        rows.append(event)
    if len(rows) < 2 or len(rows) != summary.get("frames"):
        raise ValueError("Missing frames or fewer than two observations")
    return manifest, rows


def transitions(rows, session_id):
    for first, second in zip(rows, rows[1:]):
        yield {"observation": first["path"], "next_observation": second["path"],
               "estimated_dt_s": second["midpoint_s"] - first["midpoint_s"],
               "capture_intervals_s": [[first["capture_request_s"], first["capture_complete_s"]],
                                       [second["capture_request_s"], second["capture_complete_s"]]],
               "timestamp_basis": "capture_midpoint_estimate", "session_id": session_id,
               "actions": [None, None], "reward": None, "terminated": None,
               "phase": "unlabelled", "eligible_for_action_conditioned_training": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--export", type=Path, help="New JSONL output; never overwritten")
    args = parser.parse_args()
    manifest, rows = load_video(args.session)
    session_id = hashlib.sha256((args.session / "manifest.json").read_bytes()).hexdigest()
    if args.export:
        with args.export.open("x") as stream:
            for row in transitions(rows, session_id):
                stream.write(json.dumps(row) + "\n")
    durations = sorted(r["capture_complete_s"] - r["capture_request_s"] for r in rows)
    gaps = [b["midpoint_s"] - a["midpoint_s"] for a, b in zip(rows, rows[1:])]
    print(json.dumps({"ok": True, "frames": len(rows), "transitions": len(rows)-1,
        "measured_fps": (len(rows)-1)/(rows[-1]["midpoint_s"]-rows[0]["midpoint_s"]),
        "capture_p50_ms": median(durations)*1000,
        "capture_p95_ms": durations[math.ceil(len(durations)*.95)-1]*1000,
        "maximum_frame_gap_ms": max(gaps)*1000,
        "consecutive_identical_frames": sum(a["sha256"] == b["sha256"] for a,b in zip(rows,rows[1:])),
        "actions": "unobserved", "phase_labels": "required before gameplay-only training",
        "split_group": session_id, "exact_simulation_ticks": False}, indent=2))


if __name__ == "__main__":
    main()
