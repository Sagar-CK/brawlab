from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

PLAYERS = ("player_1", "player_2")
KEYS = set("abcdefghijklmnopqrstuvwxyz") | {"space", "up", "down", "left", "right"}
ACTIONS = [[], ["left"], ["right"], ["jump"], ["left", "jump"],
           ["right", "jump"], ["light"], ["heavy"], ["dodge"],
           ["left", "light"], ["right", "light"], ["down", "light"]]


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    validate_config(config)
    config["_directory"] = str(path.parent)
    return config


def validate_config(config):
    if config.get("schema_version") != 1:
        raise ValueError("Expected config schema_version 1")
    if set(config["bindings"]) != set(PLAYERS):
        raise ValueError("Configure exactly player_1 and player_2")
    used = set()
    required = {key for action in config["actions"] for key in action}
    if len(config["actions"]) < 2 or config["actions"][0] != []:
        raise ValueError("Action zero must be idle; configure at least two actions")
    for player in PLAYERS:
        bindings = config["bindings"][player]
        if not required.issubset(bindings):
            raise ValueError(f"Missing bindings for {player}")
        keys = list(bindings.values())
        if not set(keys).issubset(KEYS) or len(set(keys)) != len(keys) or used.intersection(keys):
            raise ValueError("Player bindings must use distinct supported physical keys")
        used.update(keys)
    for action in config["actions"]:
        if len(set(action)) != len(action) or {"left", "right"}.issubset(action):
            raise ValueError("Duplicate or contradictory action")
    if not 10 <= config["action_ms"] <= 1000:
        raise ValueError("action_ms must be between 10 and 1000")
    if not 1 <= config["max_episode_steps"] <= 100000:
        raise ValueError("Invalid episode length")
    if config["image_size"] != [128, 72] or config["frame_stack"] != 4:
        raise ValueError("Initial model format uses 128x72 RGB images and four frames")
    if not 1 <= config["initial_stocks"] <= 9:
        raise ValueError("Invalid initial stocks")
    for field, lower, upper in (("capture_width", 64, 1920), ("max_step_seconds", .01, 30),
                                ("terminal_bonus", 0, 1000), ("reset_confirmations", 1, 20),
                                ("reset_timeout_seconds", 1, 60)):
        value = config[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not lower <= value <= upper:
            raise ValueError(f"Invalid {field}")
    recipe = config.get("reset_recipe", [])
    if not isinstance(recipe, list) or len(recipe) > 30:
        raise ValueError("Reset recipe must contain at most 30 bounded steps")
    for step in recipe:
        if not isinstance(step, dict) or set(step) != {"keys", "ms"}:
            raise ValueError("Reset steps require keys and ms")
        keys, ms = step["keys"], step["ms"]
        if not isinstance(keys, list) or len(set(keys)) != len(keys) or not set(keys).issubset({"return", "space", "up", "down", "left", "right"}):
            raise ValueError("Invalid reset menu controls")
        if isinstance(ms, bool) or not isinstance(ms, int) or not 10 <= ms <= 1000:
            raise ValueError("Reset duration must be an integer between 10 and 1000 ms")


def contract(config):
    """Everything that changes the meaning of model inputs, actions, or rewards."""
    return {k: config[k] for k in ("bindings", "actions", "action_ms", "image_size", "frame_stack",
                                   "initial_stocks", "terminal_bonus", "max_episode_steps")}


def action_keys(config, player, action):
    if isinstance(action, bool) or not isinstance(action, int) or not 0 <= action < len(config["actions"]):
        raise ValueError("Invalid action index")
    return [config["bindings"][player][name] for name in config["actions"][action]]

