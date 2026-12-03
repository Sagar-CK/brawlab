from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .models import WorldModel
from .storage import data_paths, file_hash, history_at, load_episode, load_model, save_model


def device_for(name):
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if name not in {"cpu", "cuda", "mps"}:
        raise ValueError("device must be auto, cpu, cuda, or mps")
    return name


def advantages(rewards, values, next_values, terminated, truncated, dt, reference_dt, gamma=0.99, lam=0.95):
    """Bootstrap time limits; never bootstrap true terminal states or cross resets."""
    output = np.zeros_like(rewards, dtype=np.float32)
    running = 0.0
    for t in reversed(range(len(rewards))):
        discount = gamma ** (float(dt[t]) / reference_dt)
        trace = lam ** (float(dt[t]) / reference_dt)
        delta = rewards[t] + discount * next_values[t] * (1 - terminated[t]) - values[t]
        running = delta + discount * trace * (not (terminated[t] or truncated[t])) * running
        output[t] = running
    return output


def train_ppo(config, checkpoint, data, output, *, epochs=4, batch_size=128, lr=3e-4,
              device="auto", seed=0, allow_fixture=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = device_for(device)
    model, previous = load_model(checkpoint, config, device=device)
    parent = file_hash(checkpoint)
    used = set(previous.get("consumed_rollouts", []))
    histories, roles, actions, old_logs, old_values, targets, advs = [], [], [], [], [], [], []
    hashes = []
    for path in data_paths(data):
        roll, meta = load_episode(path, config, allow_fixture=allow_fixture)
        if meta.get("evaluation") or meta.get("learner_hash") != parent:
            raise ValueError("PPO requires non-evaluation rollouts from this exact learner checkpoint")
        sha = file_hash(path)
        if sha in used or sha in hashes:
            raise ValueError("A rollout was already consumed or duplicated")
        slot = meta["learner_slot"]
        if slot not in (0, 1) or meta["policy_hashes"][slot] != parent:
            raise ValueError("Invalid learner identity in rollout")
        a = advantages(roll["rewards"][:, slot], roll["values"][:, slot], roll["next_values"][:, slot],
                       roll["terminated"], roll["truncated"], roll["dt"], config["action_ms"] / 1000)
        histories.extend(history_at(roll["frames"], i) for i in range(len(a)))
        roles.extend([slot]*len(a))
        actions.extend(roll["actions"][:, slot])
        old_logs.extend(roll["log_probs"][:, slot])
        old_values.extend(roll["values"][:, slot])
        targets.extend(a + roll["values"][:, slot])
        advs.extend(a)
        hashes.append(sha)
    images = np.stack(histories)
    roles, actions = np.array(roles), np.array(actions)
    old_logs, targets, advs = np.array(old_logs), np.array(targets), np.array(advs)
    if len(images) < 2:
        raise ValueError("PPO needs at least two transitions")
    advs = (advs - advs.mean()) / max(float(advs.std()), 1e-8)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    metrics, early_stop = [], False
    model.train()
    for epoch in range(epochs):
        order = rng.permutation(len(images))
        for start in range(0, len(order), batch_size):
            ix = order[start:start+batch_size]
            tensor = lambda x, dtype=None: torch.as_tensor(x, dtype=dtype, device=device)
            distribution, value = model(tensor(images[ix]), tensor(roles[ix], torch.long))
            log_prob = distribution.log_prob(tensor(actions[ix], torch.long))
            log_ratio = log_prob - tensor(old_logs[ix], torch.float32)
            ratio = log_ratio.exp()
            advantage = tensor(advs[ix], torch.float32)
            policy_loss = -torch.minimum(ratio*advantage, ratio.clamp(0.8, 1.2)*advantage).mean()
            value_loss = nn.functional.mse_loss(value, tensor(targets[ix], torch.float32))
            entropy = distribution.entropy().mean()
            loss = policy_loss + 0.5*value_loss - 0.01*entropy
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite PPO loss")
            kl = float(((ratio - 1) - log_ratio).mean().detach())
            if kl > 0.03:
                early_stop = True
                break
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            metrics.append({"epoch": epoch, "loss": float(loss.detach()), "approx_kl": kl,
                            "entropy": float(entropy.detach()), "value_loss": float(value_loss.detach())})
        if early_stop:
            break
    if not metrics:
        raise RuntimeError("No PPO update completed; check behavior-policy probabilities")
    save_model(output, model, "policy", config, parent_sha256=parent,
               iteration=int(previous.get("iteration", 0))+1, consumed_rollouts=sorted(used | set(hashes)),
               training={"algorithm": "ppo", "samples": len(images), "seed": seed, "early_kl_stop": early_stop})
    result = {"samples": len(images), "updates": len(metrics), "early_kl_stop": early_stop, "last": metrics[-1]}
    Path(str(output) + ".metrics.json").write_text(json.dumps(result, indent=2))
    return result


class WorldDataset(torch.utils.data.Dataset):
    def __init__(self, paths, config, horizon=3, allow_fixture=False):
        self.episodes, self.indices, self.horizon = [], [], horizon
        for path in paths:
            roll, meta = load_episode(path, config, allow_fixture=allow_fixture)
            episode = len(self.episodes)
            self.episodes.append(roll)
            for index in range(len(roll["actions"]) - horizon + 1):
                self.indices.append((episode, index))
        if not self.indices:
            raise ValueError("No sequence long enough for the requested horizon")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        episode, t = self.indices[index]
        data, h = self.episodes[episode], self.horizon
        return (history_at(data["frames"], t).copy(), data["actions"][t:t+h].copy(),
                data["dt"][t:t+h].astype(np.float32), data["frames"][t+4:t+4+h].copy(),
                data["rewards"][t:t+h, 0].astype(np.float32), data["terminated"][t:t+h].astype(np.float32))


def world_loss(model, batch, device):
    history, actions, elapsed, future, rewards, ended = [x.to(device) for x in batch]
    history, future = history.float()/255, future.float()/255
    hidden, losses = None, []
    for step in range(actions.shape[1]):
        predicted, reward, terminal, hidden = model(history, actions[:, step], elapsed[:, step], hidden)
        pixel_loss = nn.functional.mse_loss(predicted, future[:, step])
        event_loss = nn.functional.smooth_l1_loss(reward, rewards[:, step])
        done_loss = nn.functional.binary_cross_entropy_with_logits(terminal, ended[:, step])
        losses.append(pixel_loss + 0.1*event_loss + 0.1*done_loss)
        # Training rolls its own images forward; targets never enter future context.
        history = torch.cat([history[:, 3:], predicted], 1)
    return torch.stack(losses).mean()


def train_world(config, train_data, valid_data, output, *, epochs=5, batch_size=16, horizon=3,
                device="auto", seed=0, allow_fixture=False):
    torch.manual_seed(seed)
    device = device_for(device)
    train_paths, valid_paths = data_paths(train_data), data_paths(valid_data)
    training_ids, validation_ids = set(), set()
    for paths, ids in ((train_paths, training_ids), (valid_paths, validation_ids)):
        for path in paths:
            _, meta = load_episode(path, config, allow_fixture=allow_fixture)
            # All chunks of one collection session must stay in the same split.
            if not meta.get("session_id"):
                raise ValueError("Rollouts need session_id for leakage checks")
            ids.add(meta["session_id"])
    if training_ids & validation_ids:
        raise ValueError("Training and validation contain the same recording session")
    if {file_hash(p) for p in train_paths} & {file_hash(p) for p in valid_paths}:
        raise ValueError("Training and validation contain identical rollout files")
    train_set = WorldDataset(train_paths, config, horizon, allow_fixture)
    valid_set = WorldDataset(valid_paths, config, horizon, allow_fixture)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(valid_set, batch_size=batch_size)
    model = WorldModel(len(config["actions"])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    metrics = []
    for epoch in range(epochs):
        model.train()
        total, count = 0.0, 0
        for batch in train_loader:
            loss = world_loss(model, batch, device)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite world-model loss")
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(batch[0])
            count += len(batch[0])
        model.eval()
        valid_total, valid_count = 0.0, 0
        with torch.no_grad():
            for batch in valid_loader:
                loss = world_loss(model, batch, device)
                valid_total += float(loss) * len(batch[0])
                valid_count += len(batch[0])
        metrics.append({"epoch": epoch, "train_loss": total/count, "valid_loss": valid_total/valid_count})
    save_model(output, model, "world", config, training={"epochs": epochs, "horizon": horizon, "seed": seed,
               "training_sessions": sorted(training_ids), "validation_sessions": sorted(validation_ids)})
    Path(str(output) + ".metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics[-1]
