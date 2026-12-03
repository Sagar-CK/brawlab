"""A small fixed-budget lookahead baseline. Evaluate separately from ordinary PPO."""
import torch


@torch.no_grad()
def choose_action(policy, world, pixels, player, *, opponent, horizon=3, candidates=4, branches=3, dt=0.1):
    if min(horizon, candidates, branches) < 1:
        raise ValueError("Planning budgets must be positive")
    device = next(policy.parameters()).device
    history = torch.as_tensor(pixels, device=device)[None].float() / 255
    role = torch.tensor([player], device=device)
    other = 1-player
    distribution, _ = policy(history, role)
    options = distribution.probs[0].topk(min(candidates, world.actions)).indices
    scores = []
    for initial in options:
        outcomes = []
        for _ in range(branches):
            imagined, hidden, total, survival, discount = history.clone(), None, 0.0, 1.0, 1.0
            for step in range(horizon):
                own_dist, _ = policy(imagined, role)
                own = initial if step == 0 else own_dist.sample()[0]
                # This is a sampled opponent response, never the actual future input.
                other_dist, _ = opponent(imagined, torch.tensor([other], device=device))
                their = other_dist.sample()[0]
                joint = torch.stack([own, their] if player == 0 else [their, own])[None]
                frame, reward, terminal, hidden = world(imagined, joint, torch.tensor([dt], device=device), hidden)
                total += survival * discount * float(reward[0]) * (1 if player == 0 else -1)
                survival *= 1 - float(terminal[0].sigmoid())
                discount *= 0.99
                imagined = torch.cat([imagined[:, 3:], frame], 1)
            _, value = policy(imagined, role)
            outcomes.append(total + survival*discount*float(value[0]))
        scores.append(sum(outcomes)/len(outcomes))
    index = max(range(len(scores)), key=scores.__getitem__)
    return int(options[index]), {"candidate_actions": options.cpu().tolist(), "scores": scores,
                                  "imagined_transitions": len(options)*branches*horizon}
