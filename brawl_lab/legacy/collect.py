from __future__ import annotations

import json
import uuid
from pathlib import Path

import numpy as np
import torch

from .backend import NativeBackend
from .config import PLAYERS, contract, digest
from .env import BrawlParallelEnv
from .perception import TemplateObserver
from .planner import choose_action
from .storage import file_hash, load_model, save_episode


@torch.no_grad()
def decision(model, observation, deterministic=False):
    distribution, value = model(torch.from_numpy(observation["pixels"])[None], torch.tensor([observation["player"]]))
    action = distribution.probs.argmax(-1) if deterministic else distribution.sample()
    return int(action.item()), float(distribution.log_prob(action).item()), float(value.item())


def collect(config, policy_path, pool_path, output, *, steps=1024, seed=0,
            live_approved=False, window_id=None, evaluate=False, world_path=None):
    if not live_approved:
        raise RuntimeError("No game access without --live-approved and explicit user approval")
    if not 1 <= steps <= 100000:
        raise ValueError("steps must be between 1 and 100000")
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    rng = np.random.default_rng(seed)
    learner, _ = load_model(policy_path, config)
    learner.eval()
    if world_path and not evaluate:
        raise ValueError("Lookahead currently supports evaluation only; its actions are not PPO samples")
    world = load_model(world_path, config, kind="world")[0].eval() if world_path else None
    learner_sha = file_hash(policy_path)
    pool_path = Path(pool_path).resolve()
    pool = json.loads(pool_path.read_text())
    entries = pool.get("opponents", [])
    if not entries:
        raise ValueError("Opponent pool is empty")
    # Verify all weights before starting a live session.
    opponents = []
    for entry in entries:
        path = (pool_path.parent / entry["checkpoint"]).resolve()
        if file_hash(path) != entry["sha256"]:
            raise ValueError("Opponent checkpoint changed since pool registration")
        model, _ = load_model(path, config)
        opponents.append((entry["sha256"], model.eval()))
    calibration = Path(config["_directory"]) / config["calibration"]
    observer = TemplateObserver(calibration)
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    # NativeBackend creates this directory only after its approval/config checks.
    backend = NativeBackend(config, output, live_approved=live_approved, window_id=window_id)
    session_id = str(uuid.uuid4())
    (output / "config.json").write_text(json.dumps({k: v for k, v in config.items() if not k.startswith("_")}, indent=2))
    env = BrawlParallelEnv(backend, observer, config)
    rollouts = output / "rollouts"
    rollouts.mkdir()
    events = (output / "matches.jsonl").open("x")
    total, episode_index = 0, 0
    summary = {"source": backend.source, "steps": 0, "matches_finished": 0,
               "wins": 0, "losses": 0, "draws": 0, "error": None, "evaluation": evaluate}
    try:
        obs, _ = env.reset(options={"already_in_match": True})
        while total < steps:
            opponent_sha, opponent = opponents[int(rng.integers(len(opponents)))]
            learner_slot = episode_index % 2
            models = [learner, opponent] if learner_slot == 0 else [opponent, learner]
            hashes = [learner_sha, opponent_sha] if learner_slot == 0 else [opponent_sha, learner_sha]
            frames = [part.copy() for part in obs[PLAYERS[0]]["pixels"].reshape(4, 3, 72, 128)]
            rows = []
            terminal = truncated = False
            winner = None
            # Chunks bound RAM use without changing opponents or resetting the game.
            while total < steps and not (terminal or truncated):
                chosen = [decision(models[i], obs[p], deterministic=evaluate) for i, p in enumerate(PLAYERS)]
                actions = {p: chosen[i][0] for i, p in enumerate(PLAYERS)}
                if world is not None:
                    # Use the learner as an approximate opponent model, not the
                    # held-out opponent checkpoint or its future sampled input.
                    proposed, planning = choose_action(learner, world, obs[PLAYERS[learner_slot]]["pixels"],
                        learner_slot, opponent=learner, dt=config["action_ms"]/1000)
                    actions[PLAYERS[learner_slot]] = proposed
                    chosen[learner_slot] = (proposed, float("nan"), chosen[learner_slot][2])
                next_obs, rewards, ends, cuts, infos = env.step(actions)
                terminal, truncated = ends[PLAYERS[0]], cuts[PLAYERS[0]]
                values_next = [decision(models[i], next_obs[p], deterministic=True)[2] for i, p in enumerate(PLAYERS)]
                rows.append({"actions": [x[0] for x in chosen], "log_probs": [x[1] for x in chosen],
                    "values": [x[2] for x in chosen], "next_values": values_next,
                    "rewards": [rewards[p] for p in PLAYERS], "terminated": terminal,
                    "truncated": truncated, "dt": infos[PLAYERS[0]]["elapsed_s"]})
                frames.append(next_obs[PLAYERS[0]]["pixels"][-3:].copy())
                obs = next_obs
                total += 1
                winner = infos[PLAYERS[0]]["winner"]
                if len(rows) >= 256 or total == steps or terminal or truncated:
                    metadata = {"format": 1, "source": backend.source,
                        "contract_hash": digest(contract(config)), "policy_hashes": hashes,
                        "learner_slot": learner_slot, "learner_hash": learner_sha,
                        "opponent_hash": opponent_sha, "episode": episode_index, "seed": seed,
                        "evaluation": evaluate, "session_id": session_id,
                        "behavior": "lookahead" if world else "policy", "calibration_hash": file_hash(calibration),
                        "game_consumption": "user_verified_before_collection", "exact_simulation_ticks": False}
                    save_episode(rollouts / f"{total:09d}.npz", frames, rows, metadata)
                    frames, rows = frames[-4:], []
            result = {"episode": episode_index, "learner_slot": learner_slot, "opponent_hash": opponent_sha,
                      "terminated": terminal, "truncated": truncated, "winner": winner, "steps_so_far": total}
            events.write(json.dumps(result) + "\n")
            events.flush()
            if terminal:
                summary["matches_finished"] += 1
                summary["draws" if winner is None else ("wins" if winner == learner_slot else "losses")] += 1
            if total < steps:
                # A time-limit cut occurs inside a live match. A result-screen reset
                # recipe cannot safely recover it, so require manual intervention.
                if truncated:
                    raise RuntimeError("Episode time limit reached. Restart the match manually before another collection run.")
                obs, _ = env.reset()
            episode_index += 1
    except BaseException as error:
        summary["error"] = str(error)
        raise
    finally:
        summary["steps"] = total
        (output / "summary.json").write_text(json.dumps(summary, indent=2))
        events.close()
        env.close()
    return summary
