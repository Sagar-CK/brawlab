"""PPO on fresh Boat games with an optional fixed imitation reference."""
from pathlib import Path
import json
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from . import state_v6
from .ppo_core import ValueHead, clipped_policy_loss, generalized_advantages
from .ppo_v6 import digest, read_rollout, replay, validate_probabilities


def first_logits(policy, h):
    n = policy.head.out_features // policy.chunk
    return F.linear(h, policy.head.weight[:n], policy.head.bias[:n]).float()


def train_round(settings, n, parent, baseline, rollouts, output, previous_optimizer=None, record=lambda row: None, *, device="cuda"):
    then = time.monotonic()
    seed = settings["seed"] + n
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("highest")
    rng = np.random.default_rng(seed)
    manifest = json.loads((rollouts / "manifest.json").read_bytes())
    fixture_key = lambda r: (r["setup_id"], r["policy_slot"])
    entries = sorted(settings["train_rounds"][n-1], key=fixture_key)
    metas = sorted(manifest["games"], key=lambda m: fixture_key(m["fixture"]))
    beta = settings["reference_kl_coefficient"]
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("invalid reference KL coefficient")
    if ([m["fixture"] for m in metas] != entries or digest(parent) != manifest["behavior_sha256"]
            or (n == 1 and manifest["behavior_sha256"] != settings["parent_sha256"])
            or (beta and (baseline is None or digest(baseline) != settings["parent_sha256"]))):
        raise ValueError("incorrect fixtures, behavior checkpoint, or reference")
    c = torch.load(parent, map_location="cpu", weights_only=True)
    policy = state_v6.load_checkpoint(c).to(device)
    reference = None
    if beta:
        reference = policy if n == 1 else state_v6.load_checkpoint(torch.load(
            baseline, map_location="cpu", weights_only=True)).to(device)
    if n > 1 and c["ppo"]["round"] != n-1:
        raise ValueError("round does not follow its behavior checkpoint")
    actor_opt = torch.optim.AdamW(policy.parameters(), lr=settings["learning_rate"], weight_decay=0)
    critic = ValueHead(policy.width).to(device)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=3e-4)
    if previous_optimizer is None:
        if n != 1: raise ValueError("missing optimizer")
        torch.nn.init.zeros_(critic.net[-1].weight)
        torch.nn.init.zeros_(critic.net[-1].bias)
    else:
        critic.load_state_dict(c["ppo"]["critic"])
        state = torch.load(previous_optimizer, map_location="cpu", weights_only=True)
        if state["checkpoint_sha256"] != manifest["behavior_sha256"]:
            raise ValueError("optimizer belongs to a different policy")
        actor_opt.load_state_dict(state["actor"])
        critic_opt.load_state_dict(state["critic"])

    games = [read_rollout(rollouts, m, device) for m in metas]
    actions = sum(len(g.actions) for g in games)
    features, references, parity, targets = [], [], [], []
    with torch.no_grad():
        for g in games:
            h, lp = replay(policy, g, device)
            parity.append(validate_probabilities(lp, g.old_logp))
            features.append(h)
            if reference is not None:
                href = h if reference is policy else replay(reference, g, device)[0]
                references.append(first_logits(reference, href[:-1]).log_softmax(-1))
            v = critic(h).cpu().numpy()
            bootstrap = 0.0 if g.terminal else float(v[-1])
            targets.append(generalized_advantages(g.rewards, v[:-1], .995, .95, bootstrap)[1])
    del reference
    joined = torch.cat([h[:-1] for h in features])
    returns = torch.as_tensor(np.concatenate(targets), dtype=torch.float32, device=device)
    # Value fitting uses only this round's fresh trajectories.
    for _ in range(64):
        idx = torch.randint(actions, (512,), device=device)
        loss = F.mse_loss(critic(joined[idx]), returns[idx])
        critic_opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1., error_if_nonfinite=True)
        critic_opt.step()
    del joined
    advantages = []
    with torch.no_grad():
        for g, h in zip(games, features, strict=True):
            v = critic(h).cpu().numpy()
            adv = generalized_advantages(g.rewards, v[:-1], .995, .95, 0. if g.terminal else float(v[-1]))[0]
            advantages.append(torch.tensor(adv, dtype=torch.float32, device=device))
        sd, mean = torch.std_mean(torch.cat(advantages), unbiased=False)
        if not torch.isfinite(sd) or sd < 1e-8: raise ValueError("invalid advantages")
    del features
    span = settings["scored_ticks_per_window"]
    chunks = [(i, a, min(a+span, len(g.actions))) for i, g in enumerate(games) for a in range(0, len(g.actions), span)]
    updates = 0
    limit = settings["max_policy_steps_per_round"]
    early = False
    history = []
    for epoch in range(1, settings["epochs"]+1):
        order = rng.permutation(len(chunks))
        for pos in range(0, len(order), settings["windows_per_minibatch"]):
            group = [chunks[j] for j in order[pos:pos+settings["windows_per_minibatch"]]]
            count = sum(b-a for _, a, b in group)
            actor_opt.zero_grad(set_to_none=True)
            metrics = torch.zeros(3, device=device)
            for i, a, b in group:
                g, left = games[i], max(0, a-policy.history+1)
                obs = {k:v[left:b] for k,v in g.observation.items() if k != "static"}
                obs["static"] = g.observation["static"]
                h = policy.hidden(state_v6.batch_tensors([obs], device))[0, a-left:]
                logdist = first_logits(policy, h).log_softmax(-1)
                lp = logdist.gather(1, g.actions[a:b,None]).squeeze(1)
                objective, stat = clipped_policy_loss(lp, g.old_logp[a:b], (advantages[i][a:b]-mean)/sd,
                    torch.ones_like(lp, dtype=torch.bool), .2)
                ref_kl = metrics.new_zeros(())
                if beta:
                    ref_kl = F.kl_div(references[i][a:b], logdist, reduction="batchmean", log_target=True)
                    objective = objective + beta * ref_kl
                frac = (b-a)/count
                metrics += frac*torch.stack([stat["approx_kl"], stat["clip_fraction"], ref_kl.detach()])
                (objective*frac).backward()
            kl, fraction, ref_kl = metrics.tolist()
            if not all(map(math.isfinite, (kl,fraction,ref_kl))): raise ValueError("nonfinite PPO metric")
            if kl > settings["behavior_kl_stop"]:
                early = True
                break
            norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True).item()
            actor_opt.step()
            updates += 1
            row = dict(round=n, epoch=epoch, update=updates, gradient_norm=norm, behavior_kl=kl,
                       reference_kl=ref_kl if beta else None, clipped_fraction=fraction, minibatch_actions=count)
            history.append(row)
            if updates == 1 or updates % 8 == 0: record(row)
            if updates >= limit: break
        if early or updates >= limit: break
    if not updates: raise ValueError("zero policy updates")
    with torch.no_grad():
        post = []
        for game in games:
            _, lp = replay(policy, game, device)
            lr = lp - game.old_logp
            post.append((lr.exp()-1-lr).sum().item())
        drift = sum(post)/actions
        if not math.isfinite(drift): raise ValueError("nonfinite final policy")
    output.mkdir(parents=True, exist_ok=True)
    params = {k:t.cpu() for k,t in policy.state_dict().items()}
    delta = sum((v-c["model"][k]).float().square().sum().item() for k,v in params.items() if v.is_floating_point())**.5
    if not 0 < delta < float("inf"): raise ValueError("invalid weight change")
    step = c["step"] + updates
    checkpoint = {k:c[k] for k in ("format","config","vocab","assets","input_precision")}
    checkpoint.update(model=params, step=step, ppo=dict(round=n,parent_sha256=manifest["behavior_sha256"],
                      reference_sha256=settings["parent_sha256"] if beta else None,critic=critic.cpu().state_dict()))
    torch.save(checkpoint, output/"policy.tmp")
    (output/"policy.tmp").replace(output/"policy.pt")
    weight_sha = digest(output/"policy.pt")
    torch.save(dict(checkpoint_sha256=weight_sha,actor=actor_opt.state_dict(),critic=critic_opt.state_dict()),output/"optimizer.tmp")
    (output/"optimizer.tmp").replace(output/"optimizer.pt")
    return dict(round=n,actions=actions, games=len(games), policy_updates=updates,checkpoint_step=step,
                parent_sha256=manifest["behavior_sha256"], checkpoint_sha256=weight_sha,optimizer_sha256=digest(output/"optimizer.pt"),
                manifest_sha256=digest(rollouts/"manifest.json"), replay_checks=parity, stopped_for_kl=early,
                post_update_behavior_kl=drift, weights_delta_l2=delta, seconds=time.monotonic()-then, history=history)
