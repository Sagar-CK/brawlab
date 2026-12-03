from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .config import contract, digest
from .models import Policy, WorldModel


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_model(path, model, kind, config, **metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = {"format": 1, "kind": kind, "contract": contract(config),
               "contract_hash": digest(contract(config)), "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
               **metadata}
    with path.open("xb") as file:
        torch.save(content, file)


def load_model(path, config, kind="policy", device="cpu"):
    content = torch.load(path, map_location=device, weights_only=True)
    if content.get("format") != 1 or content.get("kind") != kind or content.get("contract_hash") != digest(contract(config)):
        raise ValueError("Checkpoint type or observation/action/reward contract mismatch")
    model = (Policy if kind == "policy" else WorldModel)(len(config["actions"])).to(device)
    model.load_state_dict(content["state_dict"])
    return model, content


def save_episode(path, frames, rows, metadata):
    if not rows:
        raise ValueError("Cannot save an empty rollout")
    arrays = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
    arrays["frames"] = np.asarray(frames, dtype=np.uint8)
    arrays["metadata"] = np.asarray(json.dumps(metadata, sort_keys=True))
    with Path(path).open("xb") as file:
        np.savez_compressed(file, **arrays)


def load_episode(path, config, *, allow_fixture=False):
    with np.load(path, allow_pickle=False) as data:
        episode = {key: data[key] for key in data.files}
    meta = json.loads(str(episode.pop("metadata")))
    if meta.get("format") != 1 or meta.get("contract_hash") != digest(contract(config)):
        raise ValueError("Rollout contract mismatch")
    if meta.get("source") != "real_brawlhalla_macos" and not allow_fixture:
        raise ValueError("Training requires real game provenance; fixture data is not accepted")
    t = len(episode["actions"])
    if t < 1 or episode["frames"].shape != (t+4, 3, 72, 128) or episode["frames"].dtype != np.uint8:
        raise ValueError("Invalid frame sequence")
    shapes = {"actions": (t, 2), "log_probs": (t, 2), "values": (t, 2), "next_values": (t, 2),
              "rewards": (t, 2), "terminated": (t,), "truncated": (t,), "dt": (t,)}
    for key, shape in shapes.items():
        # Planner actions have no meaningful PPO behavior probability.
        permitted_nan = key == "log_probs" and meta.get("evaluation") and meta.get("behavior") == "lookahead"
        if episode[key].shape != shape or (not permitted_nan and not np.isfinite(episode[key]).all()):
            raise ValueError(f"Invalid rollout field: {key}")
    if not np.issubdtype(episode["actions"].dtype, np.integer) or (episode["actions"] < 0).any() or (episode["actions"] >= len(config["actions"])).any():
        raise ValueError("Invalid discrete action")
    for key in ("terminated", "truncated"):
        if episode[key].dtype != np.bool_:
            raise ValueError(f"{key} must be boolean")
    if (episode["terminated"] & episode["truncated"]).any() or (episode["terminated"][:-1] | episode["truncated"][:-1]).any():
        raise ValueError("Rollout crosses an episode boundary")
    if (episode["dt"] <= 0).any() or (episode["dt"] > config["max_step_seconds"]).any():
        raise ValueError("Invalid elapsed times")
    if not np.allclose(episode["rewards"].sum(axis=1), 0):
        raise ValueError("Expected zero-sum stock rewards")
    return episode, meta


def history_at(frames, step):
    return frames[step:step+4].reshape(12, 72, 128)


def data_paths(directory):
    paths = sorted(Path(directory).glob("*.npz"))
    if not paths:
        raise ValueError("No rollout .npz files found")
    return paths

