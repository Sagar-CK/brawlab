"""Calibrated visual templates. Uncertain readings raise; they never become zero reward."""
from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


class PerceptionError(RuntimeError):
    pass


@dataclass(frozen=True)
class State:
    phase: str
    stocks: tuple[int, int] | None
    winner: int | None = None


class TemplateObserver:
    def __init__(self, path):
        data = json.loads(Path(path).read_text())
        if data.get("schema_version") != 1 or not data.get("templates"):
            raise ValueError("Calibration needs templates from the calibration editor")
        self.width, self.height = data["frame_size"]
        self.threshold = float(data.get("max_error", 0.06))
        self.margin = float(data.get("min_margin", 0.01))
        if not 0 < self.threshold < 1 or not 0 < self.margin < 1:
            raise ValueError("Invalid template confidence settings")
        self.groups = {}
        for item in data["templates"]:
            region, label = item["region"], str(item["label"])
            if region not in {"phase", "stock_1", "stock_2"}:
                raise ValueError("Unknown calibration region")
            if region == "phase" and label not in {"match", "win_1", "win_2", "draw"}:
                raise ValueError("Unknown phase label")
            if region != "phase" and (not label.isdigit() or not 0 <= int(label) <= 9):
                raise ValueError("Stock labels must be integers 0 through 9")
            x, y, w, h = item["box"]
            if not all(isinstance(v, int) for v in (x, y, w, h)) or min(x, y) < 0 or min(w, h) < 1 or x+w > self.width or y+h > self.height:
                raise ValueError("Calibration rectangle outside the frame")
            with Image.open(io.BytesIO(base64.b64decode(item["png"], validate=True))) as image:
                pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
            if pixels.shape != (h, w, 3):
                raise ValueError("Template dimensions do not match the selected rectangle")
            group = self.groups.setdefault(region, {"box": (x, y, w, h), "templates": []})
            if group["box"] != (x, y, w, h):
                raise ValueError("All templates for a region must use the same rectangle")
            group["templates"].append((label, pixels))
        if set(self.groups) != {"phase", "stock_1", "stock_2"}:
            raise ValueError("Need phase and both stock regions")
        phase_labels = {label for label, _ in self.groups["phase"]["templates"]}
        if not {"match", "win_1", "win_2"}.issubset(phase_labels):
            raise ValueError("Need match and both winner templates")
        for region in ("stock_1", "stock_2"):
            if len({label for label, _ in self.groups[region]["templates"]}) < 2:
                raise ValueError("Stock recognition needs multiple distinct counts")

    def classify(self, pixels, region):
        group = self.groups[region]
        x, y, w, h = group["box"]
        crop = pixels[y:y+h, x:x+w]
        errors = {}
        for label, template in group["templates"]:
            error = float(np.abs(crop - template).mean())
            errors[label] = min(error, errors.get(label, float("inf")))
        ranking = sorted(errors.items(), key=lambda pair: pair[1])
        if ranking[0][1] > self.threshold or (len(ranking) > 1 and ranking[1][1] - ranking[0][1] < self.margin):
            raise PerceptionError(f"Uncertain {region}: {ranking[:2]}")
        return ranking[0][0]

    def read(self, path):
        with Image.open(path) as image:
            if image.size != (self.width, self.height):
                raise PerceptionError("Game image size changed; recalibrate the HUD")
            pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
        phase = self.classify(pixels, "phase")
        if phase == "match":
            stocks = (int(self.classify(pixels, "stock_1")), int(self.classify(pixels, "stock_2")))
            return State(phase, stocks)
        return State(phase, None, {"win_1": 0, "win_2": 1, "draw": None}[phase])


class StockReward:
    def __init__(self, terminal_bonus):
        self.bonus = float(terminal_bonus)
        self.previous = None
        self.finished = False

    def reset(self, state):
        if state.phase != "match" or state.stocks is None or min(state.stocks) <= 0:
            raise PerceptionError("Reset did not produce a playable match")
        self.previous, self.finished = state.stocks, False

    def update(self, state):
        if self.previous is None or self.finished:
            raise RuntimeError("Reward needs reset before another transition")
        if state.phase != "match":
            # Result screens may hide the last stock change. Use the terminal bonus
            # only, never invent a final stock reading.
            self.finished = True
            reward = 0.0 if state.winner is None else (self.bonus if state.winner == 0 else -self.bonus)
            return (reward, -reward), True
        if state.stocks is None:
            raise PerceptionError("Match has no stock reading")
        losses = tuple(a-b for a, b in zip(self.previous, state.stocks))
        if any(loss < 0 or loss > 1 for loss in losses):
            raise PerceptionError("Unexpected stock jump: menu, reset, missed interval, or perception error")
        self.previous = state.stocks
        reward = float(losses[1] - losses[0])
        # Zero stocks alone need not prove the final result; wait for a result screen.
        return (reward, -reward), False

