"""One full-batch PPO update from verified, freshly sampled v6 games.

Each scored decision sees the full live receptive field. The last state supplies
a bootstrap value for capped games and is never assigned an unapplied action.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from . import state_v6
from .ppo_core import ValueHead, clipped_policy_loss, generalized_advantages, reference_kl


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@dataclass
class Rollout:
    observation: dict
    actions: torch.Tensor
    old_logp: torch.Tensor
    rewards: np.ndarray
    terminal: bool


def read_rollout(folder, meta, device):
    path = folder / meta["file"]
    if path.parent != folder or digest(path) != meta["sha256"]:
        raise ValueError("rollout checksum differs")
    with np.load(path, allow_pickle=False) as data:
        observation = {k: data[k] for k in (*state_v6.PER_TICK, "static")}
        a, p, r = data["actions"], data["logp"], data["rewards"]
        if (len(a) != meta["actions"] or len(a) == 0 or a.shape != p.shape or p.shape != r.shape
                or any(len(observation[k]) != len(a) + 1 for k in state_v6.PER_TICK)
                or not np.isfinite(p).all() or not np.isfinite(r).all() or np.any(p > 0)
                or bool(data["terminated"]) != meta["terminated"]):
            raise ValueError("invalid rollout alignment or values")
        return Rollout(observation, torch.from_numpy(a).long().to(device), torch.from_numpy(p).float().to(device),
                       r, bool(data["terminated"]))


def windows(observation, length, history, device, stride=128):
    """Yield contiguous scored slices plus their preceding history, including tick zero."""
    for start in range(0, length, stride):
        end = min(start + stride, length)
        left = max(0, start - history + 1)
        batch = {k: v[left:end] for k, v in observation.items() if k != "static"}
        batch["static"] = observation["static"]
        yield slice(start, end), start - left, state_v6.batch_tensors([batch], device)


def sampled_logp(policy, features, actions):
    # Only the first action head is sampled when Boat commits one tick at a time.
    logits = policy.head(features).unflatten(-1, (policy.chunk, -1))[:, 0]
    return torch.log_softmax(logits.float(), -1).gather(-1, actions[:, None]).squeeze(-1)


@torch.no_grad()
def replay(policy, game, device):
    features = []
    for _, burn, batch in windows(game.observation, len(game.actions) + 1, policy.history, device):
        features.append(policy.hidden(batch)[0, burn:])
    features = torch.cat(features)
    logp = sampled_logp(policy, features[:-1], game.actions)
    return features, logp


def validate_probabilities(logp, recorded):
    error = (logp - recorded).abs()
    if not torch.isfinite(error).all() or error.mean().item() > 0.0003 or error.max().item() > 0.01:
        raise ValueError(f"sampled action probability mismatch: mean {error.mean().item()}, max {error.max().item()}")
    return {"mean_absolute_logp_error": error.mean().item(), "max_absolute_logp_error": error.max().item(),
            "max_initial_ratio_error": ((logp - recorded).exp() - 1).abs().max().item()}


def update(parent, rollouts, output, *, device):
    started = time.monotonic()
    manifest = json.loads((rollouts / "manifest.json").read_bytes())
    if digest(parent) != manifest["behavior_sha256"]:
        raise ValueError("parent differs from rollout behavior policy")
    if {m["fixture"]["policy_slot"] for m in manifest["games"]} != {0, 1} or len(manifest["games"]) != 2:
        raise ValueError("smoke update requires both fresh games")
    torch.manual_seed(101)
    torch.set_float32_matmul_precision("highest")
    c = torch.load(parent, map_location="cpu", weights_only=True)
    policy = state_v6.load_checkpoint(c).to(device)
    games = [read_rollout(rollouts, meta, device) for meta in manifest["games"]]
    critic = ValueHead(policy.width).to(device)
    # The value starts at zero before fitting to these first two games.
    torch.nn.init.zeros_(critic.net[-1].weight)
    torch.nn.init.zeros_(critic.net[-1].bias)
    features, checks = [], []
    for game in games:
        f, logp = replay(policy, game, device)
        checks.append(validate_probabilities(logp, game.old_logp))
        features.append(f)
    actions = sum(len(g.actions) for g in games)
    joined = torch.cat([f[:-1] for f in features])
    returns = torch.tensor(np.concatenate([
        generalized_advantages(g.rewards, np.zeros_like(g.rewards), 0.995, 1.0)[1] for g in games
    ]), device=device, dtype=torch.float32)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=3e-4)
    for _ in range(32):
        idx = torch.randint(actions, (min(512, actions),), device=device)
        loss = (critic(joined[idx]) - returns[idx]).square().mean()
        critic_opt.zero_grad(set_to_none=True)
        loss.backward()
        critic_opt.step()
    advantages = []
    with torch.no_grad():
        for g, f in zip(games, features, strict=True):
            v = critic(f).cpu().numpy()
            adv, _ = generalized_advantages(g.rewards, v[:-1], 0.995, 0.95, 0.0 if g.terminal else float(v[-1]))
            advantages.append(torch.as_tensor(adv, device=device, dtype=torch.float32))
        std, mean = torch.std_mean(torch.cat(advantages), unbiased=False)
        if not torch.isfinite(std) or std < 1e-8:
            raise ValueError("no finite advantage variation")
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-5, weight_decay=0)
    optimizer.zero_grad(set_to_none=True)
    for game, adv in zip(games, advantages, strict=True):
        for section, burn, batch in windows(game.observation, len(game.actions), policy.history, device):
            f = policy.hidden(batch)[0, burn:]
            lp = sampled_logp(policy, f, game.actions[section])
            old = game.old_logp[section]
            mask = torch.ones_like(old, dtype=torch.bool)
            objective, _ = clipped_policy_loss(lp, old, (adv[section] - mean) / std, mask, clip=0.2)
            # For this first update the behavior policy is also the imitation reference.
            kl = reference_kl(lp, old, mask)
            ((objective + 0.02 * kl) * (len(old) / actions)).backward()
    norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True).item()
    if norm <= 0:
        raise ValueError("zero policy gradient")
    optimizer.step()
    with torch.no_grad():
        params = {k: t.cpu() for k, t in policy.state_dict().items()}
        delta = sum((v.float() - c["model"][k].float()).square().sum().item() for k, v in params.items()
                    if v.is_floating_point()) ** 0.5
        if not np.isfinite(delta) or delta == 0:
            raise ValueError("checkpoint did not change")
        drift = []
        for g in games:
            _, lp = replay(policy, g, device)
            if not torch.isfinite(lp).all():
                raise ValueError("post-update replay failed")
            drift.append((lp - g.old_logp).abs().mean().item())
    report = dict(parent_sha256=manifest["behavior_sha256"], manifest_sha256=digest(rollouts / "manifest.json"),
                  policy_updates=1, critic_warmup_steps=32, actions=actions, games=len(games),
                  actions_by_game=[len(g.actions) for g in games], parity_by_game=checks,
                  gradient_norm=norm, weights_delta_l2=delta, mean_abs_logp_change_by_game=drift,
                  seconds=time.monotonic() - started)
    checkpoint = {k: c[k] for k in ("format", "config", "vocab", "assets", "input_precision")}
    checkpoint.update(model=params, step=c["step"] + 1, ppo={"update": 1, "parent_step": c["step"],
                      "critic": critic.cpu().state_dict(), "critic_config": critic.config(), "report": report})
    output.mkdir(parents=True, exist_ok=True)
    temp = output / "policy.tmp"
    torch.save(checkpoint, temp)
    temp.replace(output / "policy.pt")
    return dict(**report, checkpoint_sha256=digest(output / "policy.pt"))
