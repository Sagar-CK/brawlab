"""Subprocess bridge for a future learned policy. No game or model is simulated here."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path


class MacBrawl:
    def __init__(self, window_id: int, output: str | Path, binary: str | Path | None = None):
        self.binary = Path(binary or Path(__file__).resolve().parents[1] / "mac-adapter/bin/brawl-mac")
        if not self.binary.is_file():
            raise FileNotFoundError(f"Build the native adapter first: {self.binary}")
        self.window_id = str(window_id)
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.sequence = 0

    def _call(self, *args: str) -> dict:
        # act releases keys on SIGTERM, Escape, focus loss, and normal completion.
        process = subprocess.Popen([str(self.binary), *args], text=True,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            stdout, stderr = process.communicate(timeout=20)
        except BaseException:
            process.terminate()
            try:
                process.communicate(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
            raise
        lines = [line for line in stdout.splitlines() if line.strip()]
        if process.returncode:
            raise RuntimeError("\n".join(lines) or stderr)
        if not lines:
            raise RuntimeError("Native adapter returned no JSON")
        result = json.loads(lines[-1])
        if result.get("ok") is False:
            raise RuntimeError(result.get("error", "Adapter failed"))
        return result

    def observe(self) -> dict:
        path = self.output / f"observation_{time.time_ns()}_{self.sequence:06d}.jpg"
        self.sequence += 1
        return self._call("observe", "--window-id", self.window_id, "--out", str(path))

    def step(self, keys: list[str], milliseconds: int = 100) -> dict:
        """Real-time observation/action/observation, with measured capture timing.

        Reward and terminal state are unknown; this deliberately does not pretend
        to be a complete Gym environment. The game continues during all captures.
        """
        before = self.observe()
        action = self._call("act", "--window-id", self.window_id,
                            "--keys", ",".join(keys) or "none", "--ms", str(milliseconds))
        after = self.observe()
        transition = {"before": before, "action": action, "after": after,
                      "reward": None, "terminated": None,
                      "opponent_action": None, "exact_simulation_ticks": False}
        with (self.output / "requested_transitions.jsonl").open("a") as file:
            file.write(json.dumps(transition) + "\n")
        return transition

    def reset(self) -> None:
        raise NotImplementedError("Restart the local match manually. Arbitrary state restoration is unavailable.")
