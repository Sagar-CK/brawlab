"""Re-simulate a recorded arena match in the private copy and save the rendered frame after every 16 ms step.

The arena build (data/game-mod, offline and sandboxed) replays both fighters' logged input masks with the match's
forced seed, stage and bot levels, so the game re-runs the same match (no bot think, no policy server). With
capture on, warp.json "step_per_frame" runs exactly one step per rendered frame, and the frame is read back from
Stage3D (Context3D.drawToBitmapData, plus the display-list HUD) into <out>/frames/<t>.jpg, where t is the
match-relative time in ms (the t_ms of brawl_lab.collector_dataset and the t of a .policy.npz). The script then
checks that the re-simulated state log equals the original, and encodes an MP4 if ffmpeg is available.

Usage: python -m brawl_lab.state_render runs/arena/RUN/matches/M.json --out runs/arena/render/NAME [--no-capture]
       [--prefix R --instance 9]   (copy R9: the render-only build that also logs the camera to camera.jsonl;
       prefix R keeps it out of "arena.sh stop" and the evals, which use A1..AN)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import time
import zlib
from pathlib import Path

import numpy as np

from .collector_dataset import record_dtype

REPO = Path(__file__).resolve().parents[1]
GAME_MOD = REPO / "data" / "game-mod"
INSTANCE = "BrawlhallaAirA1"
STATE = Path.home() / "BrawlLabState" / "arena" / INSTANCE


def load(header_path):
    h = json.loads(Path(header_path).read_text())
    blob = zlib.decompress(Path(str(header_path)[:-5] + ".bin.z").read_bytes())
    return h, np.frombuffer(blob, dtype=record_dtype(h))


def write_inputs(h, rec, path):
    """Held mask of every fighter at every logged step, by step index from the first logged tick."""
    alias = h["layout"]["aliases"]["input_mask"]
    masks = np.stack([rec[f"e{e}_{alias}"].astype(np.uint32) for e in h["entity_ids"]], 1)
    start = (h["result"]["match_start"] - int(rec["t"][0])) // 16
    path.write_bytes(struct.pack("<iiii", 0x31494C42, masks.shape[1], masks.shape[0], start) + masks.astype("<u4").tobytes())


def compare(h0, r0, h1, r1):
    """Ticks from match start on which every logged column agrees, and the first tick (ms) where they differ.

    Many integer fields are absolute game-time stamps (time since launch), which differ between runs by the
    offset between the two match starts; those count as equal when they agree relative to match start."""
    s0, s1 = h0["result"]["match_start"], h1["result"]["match_start"]
    a, b = r0[r0["t"] >= s0], r1[r1["t"] >= s1]
    n = min(len(a), len(b))
    names = [c for c in a.dtype.names if c != "t"]
    diff = np.zeros(n, dtype=bool)
    shifted = []
    for c in names:
        x, y = a[c][:n], b[c][:n]
        if x.dtype.kind == "f":
            same = (x == y) | (np.isnan(x) & np.isnan(y))
        else:
            same = x == y
            stamp = x.astype(np.int64) - s0 == y.astype(np.int64) - s1
            if (stamp & ~same).any():
                shifted.append(c)
            same |= stamp
        diff |= ~same
    first = int(np.argmax(diff)) if diff.any() else None
    return {"ticks_original": len(a), "ticks_replay": len(b), "identical": first is None and len(a) == len(b),
            "first_diff_ms": first * 16 if first is not None else None,
            "columns": len(names), "time_stamp_columns": len(shifted),
            "kos_original": [(k["id"], k["t"] - h0["result"]["match_start"]) for k in h0["result"]["kos"]],
            "kos_replay": [(k["id"], k["t"] - h1["result"]["match_start"]) for k in h1["result"]["kos"]]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("match", type=Path, help="Header .json of an arena match (needs a forced seed)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-capture", action="store_true", help="Headless re-simulation only (determinism check)")
    parser.add_argument("--format", choices=["jpg", "png"], default="jpg")
    parser.add_argument("--quality", type=int, default=85)
    parser.add_argument("--no-hud", action="store_true")
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--instance", type=int, default=1, help="Arena copy <prefix><i> to render with")
    parser.add_argument("--prefix", default="A", help="Copy name prefix (arena.sh ARENA_PREFIX)")
    args = parser.parse_args()
    global INSTANCE, STATE
    copy = f"{args.prefix}{args.instance}"
    INSTANCE = f"BrawlhallaAir{copy}"
    STATE = Path.home() / "BrawlLabState" / "arena" / INSTANCE
    proc = f"arena-apps/Brawlhalla{copy}.app/Contents/MacOS/Brawlhalla"
    env = {**os.environ, "ARENA_PREFIX": args.prefix}
    h0, r0 = load(args.match)
    cfg0 = h0["config"]
    if cfg0.get("forced_seed") is None:
        raise SystemExit("match has no forced seed; only arena matches with a schedule can be re-simulated")
    if subprocess.run(["pgrep", "-f", proc], capture_output=True).stdout:
        raise SystemExit(f"arena copy {copy} is running; stop it first")
    args.out.mkdir(parents=True, exist_ok=False)
    inputs = (args.out / "inputs.bin").resolve()  # AIR needs an absolute native path
    write_inputs(h0, r0, inputs)
    STATE.mkdir(parents=True, exist_ok=True)
    for name in ("STOP", "status.json", "errors.log"):
        (STATE / name).unlink(missing_ok=True)
    for name in ("matches", "frames"):
        if (STATE / name).exists():
            dest = STATE.parents[1] / "arena-archive" / f"{copy}-{name}-{int(time.time())}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(STATE / name), dest)
    entry = {"seed": cfg0["forced_seed"], "stage": cfg0["stage_requested"], "difficulty": cfg0["difficulty"],
             "inputs": str(inputs)}
    auto = {"enabled": True, "matches": 1, "lives": cfg0.get("lives") or 3, "mode": cfg0.get("mode", "1v1StockRanked"),
            "boot_delay_ms": 15000, "boot_rescue_ms": 5000, "end_delay_ms": 1000, "exit_when_done": True,
            "schedule": [entry]}
    capture = not args.no_capture
    if capture:
        auto["capture"] = {"enabled": True, "format": args.format, "quality": args.quality, "hud": not args.no_hud}
    (STATE / "autoplay.json").write_text(json.dumps(auto))
    (STATE / "warp.json").write_text(json.dumps({"speed": 1000, "max_ms_per_frame": 1000, "per_step_think": True,
                                                 "headless": not capture, "mute": True, "fps": 1000, "log": True,
                                                 "hide_window": True, "step_per_frame": capture}))
    started = time.time()
    subprocess.run([str(GAME_MOD / "scripts" / "arena.sh"), "start", str(args.instance), str(args.instance)],
                   capture_output=True, env=env)
    try:
        while time.time() - started < args.timeout:
            if not subprocess.run(["pgrep", "-f", proc], capture_output=True).stdout:
                break
            time.sleep(5)
    finally:  # stop only this copy, so other arena copies (evals) keep running
        (STATE / "STOP").touch()
        for _ in range(20):
            if not subprocess.run(["pgrep", "-f", proc], capture_output=True).stdout:
                break
            time.sleep(1)
        subprocess.run(["pkill", "-f", proc], capture_output=True)
    headers = sorted((STATE / "matches").glob("*.json"))
    if not headers:
        raise SystemExit("no re-simulated match was written; see " + str(STATE / "errors.log"))
    h1, r1 = load(headers[-1])
    for f in headers[-1].parent.glob(headers[-1].name[:-5] + ".*"):
        shutil.copy2(f, args.out / f.name)
    report = {"original": str(args.match), "replay": headers[-1].name, "wall_seconds": round(time.time() - started),
              "match_real_ms": h1["ticks"].get("real_ms"), "sim_ms": len(r1) * 16, **compare(h0, r0, h1, r1),
              "capture": h1.get("capture"), "capture_stats": h1.get("capture_stats")}
    if capture and h1.get("capture"):
        frames_src = Path(h1["capture"]["dir"])
        frames = args.out / "frames"
        shutil.move(str(frames_src), frames)
        if (frames / "camera.jsonl").exists():
            shutil.move(str(frames / "camera.jsonl"), args.out / "camera.jsonl")
        files = sorted(frames.glob("*." + args.format))
        ticks = [int(f.stem) for f in files]
        report["frames"] = {"dir": str(frames), "count": len(files), "first_ms": ticks[0] if ticks else None,
                            "last_ms": ticks[-1] if ticks else None,
                            "missing": int((ticks[-1] - ticks[0]) // 16 + 1 - len(ticks)) if ticks else None,
                            "naming": "frames/<t>.jpg, t = match-relative ms (7 digits), one per 16 ms step"}
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg and files:
            mp4 = args.out / "match.mp4"
            r = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", "62.5", "-pattern_type", "glob", "-i",
                                str(frames / ("*." + args.format)), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(mp4)], capture_output=True, text=True)
            report["mp4"] = str(mp4) if r.returncode == 0 else ("ffmpeg failed: " + r.stderr[-300:])
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
