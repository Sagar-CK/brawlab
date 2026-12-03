"""Bounded replay transport. Requested steps are never treated as engine ticks."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

from .backend import NativeBackend


class ReplayBackend(NativeBackend):
    """Only observation/F5/F6, with focus/Escape guards in the native process."""

    def __init__(self, output, *, live_approved=False, width=1280, activate=False):
        if not live_approved:
            raise RuntimeError("Replay control requires --live-approved")
        if not 512 <= width <= 1920:
            raise ValueError("Replay capture width must be 512...1920")
        root = Path(output)
        root.mkdir(parents=True, exist_ok=False)
        self.log = (root / "native.stderr.log").open("w")
        self.protocol = (root / "native.protocol.jsonl").open("w")
        self.process, self.sequence, self.pending = None, 0, b""
        binary = Path(__file__).resolve().parents[2] / "legacy/mac-adapter/bin/brawl-mac"
        try:
            self.process = subprocess.Popen([str(binary), "serve-replay", "--out", str(root / "frames"),
                "--width", str(width), "--activate", str(activate).lower(), "--countdown", "0"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, bufsize=0)
            ready = self._read(timeout=30)
            if not ready.get("ready") or ready.get("mode") != "replay":
                raise RuntimeError(f"Replay transport did not initialize: {ready}")
        except BaseException:
            self.close()
            raise

    def frame_step(self, count=1, direction="forward", hold_ms=20, gap_ms=20):
        if type(count) is not int or not 1 <= count <= 100 or direction not in {"forward", "backward"}:
            raise ValueError("Use 1...100 steps and forward/backward direction")
        return self._request("replay_step", count=count, direction=direction, hold_ms=hold_ms, gap_ms=gap_ms)

    def step(self, *args, **kwargs):
        raise RuntimeError("Replay transport cannot issue fighter controls")

    def menu(self, *args, **kwargs):
        raise RuntimeError("Replay transport cannot navigate game menus")
