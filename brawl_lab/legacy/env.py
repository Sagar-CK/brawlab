from __future__ import annotations

import time
from collections import deque

import gymnasium as gym
import numpy as np
from PIL import Image
from pettingzoo import ParallelEnv

from .config import PLAYERS, action_keys
from .perception import PerceptionError, StockReward


class BrawlParallelEnv(ParallelEnv):
    metadata = {"name": "brawl_mac_v0", "render_modes": []}

    def __init__(self, backend, observer, config):
        self.backend, self.observer, self.config = backend, observer, config
        self.possible_agents = list(PLAYERS)
        self.agents = []
        self.frames = deque(maxlen=config["frame_stack"])
        width, height = config["image_size"]
        self.observation_spaces = {p: gym.spaces.Dict({
            "pixels": gym.spaces.Box(0, 255, (config["frame_stack"]*3, height, width), np.uint8),
            "player": gym.spaces.Discrete(2)}) for p in PLAYERS}
        self.action_spaces = {p: gym.spaces.Discrete(len(config["actions"])) for p in PLAYERS}
        self.reward = StockReward(config["terminal_bonus"])
        self.last_capture = None
        self.steps = 0

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def _append(self, capture):
        with Image.open(capture["path"]) as image:
            pixels = np.asarray(image.convert("RGB").resize(tuple(self.config["image_size"])), dtype=np.uint8)
        self.frames.append(pixels.transpose(2, 0, 1).copy())
        self.last_capture = capture

    def _observations(self):
        pixels = np.concatenate(list(self.frames), axis=0)
        return {p: {"pixels": pixels.copy(), "player": i} for i, p in enumerate(PLAYERS)}

    def reset(self, seed=None, options=None):
        if seed is not None:
            for i, p in enumerate(PLAYERS):
                self.action_spaces[p].seed(seed+i)
        # Seeding action sampling does not seed the external game engine.
        if options and options.get("already_in_match"):
            capture = self.backend.observe()
        else:
            recipe = self.config.get("reset_recipe", [])
            if not recipe:
                raise RuntimeError("Automatic reset has no calibrated recipe; first reset can use already_in_match=True")
            capture = self.backend.observe()
            state = self.observer.read(capture["path"])
            if state.phase == "match":
                raise RuntimeError("Reset recipe only runs from a recognized result screen")
            for step in recipe:
                capture = self.backend.menu(step["keys"], int(step["ms"]))
            deadline = time.monotonic() + self.config["reset_timeout_seconds"]
            confirmations = 0
            while time.monotonic() < deadline:
                capture = self.backend.observe()
                try:
                    state = self.observer.read(capture["path"])
                    good = state.phase == "match" and state.stocks == (self.config["initial_stocks"],)*2
                except PerceptionError:
                    good = False
                confirmations = confirmations + 1 if good else 0
                if confirmations >= self.config["reset_confirmations"]:
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError("Reset recipe failed visual verification")
        state = self.observer.read(capture["path"])
        if state.stocks != (self.config["initial_stocks"],)*2:
            raise PerceptionError("Expected a fresh match with configured initial stocks")
        self.reward.reset(state)
        self.frames.clear()
        for _ in range(self.config["frame_stack"]):
            self._append(capture)
        self.agents, self.steps = list(PLAYERS), 0
        return self._observations(), {p: {"capture": capture, "engine_seeded": False} for p in PLAYERS}

    def step(self, actions):
        if not self.agents or set(actions) != set(PLAYERS):
            raise ValueError("Provide both agents' actions after reset")
        before = self.last_capture
        if any(not isinstance(actions[p], (int, np.integer)) or isinstance(actions[p], bool) for p in PLAYERS):
            raise ValueError("Actions must be integer indices")
        keys = [action_keys(self.config, p, int(actions[p])) for p in PLAYERS]
        capture = self.backend.step(keys, self.config["action_ms"])
        elapsed = capture["capture_complete_s"] - before["capture_complete_s"]
        if not 0 < elapsed <= self.config["max_step_seconds"]:
            raise RuntimeError("Step timing exceeded configured limits")
        state = self.observer.read(capture["path"])
        rewards, terminal = self.reward.update(state)
        self._append(capture)
        self.steps += 1
        truncated = self.steps >= self.config["max_episode_steps"] and not terminal
        observations = self._observations()
        info = {p: {"capture": capture, "before": before, "elapsed_s": elapsed,
                    "stocks": state.stocks, "winner": state.winner, "exact_simulation_ticks": False,
                    "source": self.backend.source} for p in PLAYERS}
        if terminal or truncated:
            self.agents = []
        return observations, dict(zip(PLAYERS, rewards)), {p: terminal for p in PLAYERS}, {p: truncated for p in PLAYERS}, info

    def close(self):
        self.backend.close()


class SinglePlayerEnv(gym.Env):
    """Expose one learner against a fixed callable opponent to Gymnasium."""
    def __init__(self, parallel, opponent):
        self.parallel, self.opponent = parallel, opponent
        self.observation_space = parallel.observation_space(PLAYERS[0])
        self.action_space = parallel.action_space(PLAYERS[0])
        self.other = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        obs, info = self.parallel.reset(seed=seed, options=options)
        self.other = obs[PLAYERS[1]]
        return obs[PLAYERS[0]], info[PLAYERS[0]]

    def step(self, action):
        obs, rewards, ends, cuts, info = self.parallel.step({PLAYERS[0]: int(action), PLAYERS[1]: int(self.opponent(self.other))})
        self.other = obs[PLAYERS[1]]
        return obs[PLAYERS[0]], rewards[PLAYERS[0]], ends[PLAYERS[0]], cuts[PLAYERS[0]], info[PLAYERS[0]]

    def close(self):
        self.parallel.close()
