from __future__ import annotations

import json
import selectors
import subprocess
import time
from pathlib import Path


class NativeBackend:
    source = "real_brawlhalla_macos"

    def __init__(self, config, output, *, live_approved=False, window_id=None, countdown=5):
        if not live_approved:
            raise RuntimeError("Live operation requires explicit approval and --live-approved")
        if not config.get("controls_verified") or not config.get("calibration_reviewed"):
            raise RuntimeError("Verify controls and review HUD calibration before automated collection")
        if not config.get("two_player_routing_verified"):
            raise RuntimeError("Independent two-player input routing on macOS is unverified; self-play remains disabled")
        root = Path(output)
        root.mkdir(parents=True, exist_ok=False)
        binary = Path(__file__).resolve().parents[2] / "legacy/mac-adapter/bin/brawl-mac"
        self.log = (root / "native.stderr.log").open("w")
        self.protocol = (root / "native.protocol.jsonl").open("w")
        self.process = None
        self.sequence = 0
        args = [str(binary), "serve", "--out", str(root / "frames"), "--width", str(config["capture_width"]),
                "--countdown", str(countdown)]
        if window_id is not None:
            args.extend(["--window-id", str(window_id)])
        try:
            self.process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, bufsize=0)
            self.pending = b""
            ready = self._read(timeout=30)
            if not ready.get("ready") or ready.get("protocol") != 1:
                raise RuntimeError(f"Native interface did not initialize: {ready}")
        except BaseException:
            self.close()
            raise

    def _read(self, timeout=20):
        deadline = time.monotonic() + timeout
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            while b"\n" not in self.pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise TimeoutError("Native response timed out")
                chunk = self.process.stdout.read(65536)
                if not chunk:
                    raise RuntimeError("Native interface exited; inspect native.stderr.log")
                self.pending += chunk
                if len(self.pending) > 1_000_000:
                    raise RuntimeError("Oversized native response")
        line, self.pending = self.pending.split(b"\n", 1)
        result = json.loads(line)
        self.protocol.write(json.dumps({"response": result}) + "\n")
        self.protocol.flush()
        if not result.get("ok"):
            raise RuntimeError(result.get("error", "Native interface failed"))
        return result

    def _request(self, command, **kwargs):
        self.sequence += 1
        request = {"id": str(self.sequence), "command": command, **kwargs}
        self.protocol.write(json.dumps({"request": request}) + "\n")
        self.protocol.flush()
        try:
            self.process.stdin.write((json.dumps(request) + "\n").encode())
            response = self._read()
            if response.get("id") != request["id"]:
                raise RuntimeError("Native protocol response ID mismatch")
            return response
        except BaseException:
            self.close()
            raise

    def observe(self):
        return self._request("observe")

    def step(self, players, milliseconds):
        return self._request("step", players=players, ms=milliseconds)

    def menu(self, keys, milliseconds):
        if not set(keys).issubset({"return", "up", "down", "left", "right", "space"}):
            raise ValueError("Menu recipe only accepts arrows, return, or space")
        return self._request("menu", keys=keys, ms=milliseconds)

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                try:
                    self.process.stdin.close()
                    self.process.terminate()
                    self.process.wait(timeout=3)
                except (BrokenPipeError, subprocess.TimeoutExpired):
                    self.process.kill()
                    self.process.wait()
            if self.process.stdout:
                self.process.stdout.close()
            self.process = None
        self.log.close()
        self.protocol.close()
