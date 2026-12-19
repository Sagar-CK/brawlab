"""Prepare the two single-seed PPO controls without changing the published run."""
from pathlib import Path
import hashlib
import json
import random
import runpy
import sys

HERE = Path(__file__).resolve().parent
EX = HERE.parent
ROOT = EX.parent
ORIGINAL = EX / "ppo-bots-20261128"
BANKS = EX / "size-pilot-20261115"
OUT = ROOT / "runs" / HERE.name
MILESTONES = (32, 128, 256, 512, 1024, 2048, 3072, 4096, 5120, 6144, 8192)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fixtures(value):
    if isinstance(value, list):
        for item in value:
            yield from fixtures(item)
    elif isinstance(value, dict):
        if "seed" in value:
            yield value
        for item in value.values():
            yield from fixtures(item)


def extend(original, other):
    """Continue the same roster, stage and two-slot sampling design."""
    dev = read(BANKS / "development-bank.json")["setups"]
    stages = sorted({row["stage"] for row in dev})
    fighters = sorted({name for row in dev for name in row["legends"]})
    used, pairs = set(), set()
    for row in fixtures([original, other]):
        used.update(row[k] for k in ("seed", "policy_rng_seed") if k in row)
        if "stage" in row and "legends" in row:
            pairs.add((row["stage"], *sorted(row["legends"])))
    rounds = list(original["train_rounds"])
    rng = random.Random(20261216)
    for n in range(len(rounds) + 1, 1025):
        batch = []
        for template in rounds[0][::2]:
            level = template["opponent_level"]
            while True:
                seed = rng.randrange(1, 2**31 - 2)
                stage, legends = rng.choice(stages), rng.sample(fighters, 2)
                pair = (stage, *sorted(legends))
                if pair not in pairs and used.isdisjoint((seed, seed + 1)):
                    break
            pairs.add(pair)
            used.update((seed, seed + 1))
            for slot in (0, 1):
                batch.append(dict(template, setup_id=f"ppo-train-{n}-{level}", seed=seed, stage=stage,
                                  legends=legends, policy_slot=slot, policy_rng_seed=seed + slot,
                                  difficulty=[level, 8] if slot else [8, level]))
        rounds.append(batch)
    return rounds


def initialize(path, parent, seed):
    import torch
    from brawl_lab import state_v6
    # Only the input schema, vocabulary and static game data are shared with A.
    blank = {k: parent[k] for k in ("format", "input_precision", "config", "assets", "vocab")}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = state_v6.Policy(blank["vocab"], blank["assets"], **blank["config"])
    if not path.exists():
        torch.save(dict(blank, model=model.state_dict(), step=0), path)
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    if checkpoint["step"] != 0 or "ppo" in checkpoint or set(checkpoint) != set(blank) | {"step", "model"}:
        raise ValueError("unexpected scratch state")
    restored = state_v6.load_checkpoint(checkpoint)
    if any(not torch.equal(t, restored.state_dict()[k]) for k, t in model.state_dict().items()):
        raise ValueError("scratch initialization differs from the frozen seed")


def plans(scratch_sha256, exclusions=()):
    """Rebuild the frozen schedules without loading weights or starting a game."""
    original = read(ORIGINAL / "through-4096.json")
    extra = [read(p) for p in (BANKS / "development-bank.json", BANKS / "final-bank.json",
                               BANKS / "reserved-seeds.json", *EX.glob("selfplay*/schedule.json"))]
    extra.extend(exclusions)
    result = {}
    rounds = extend(original, extra)
    final = runpy.run_path(str(EX / "final-test-20261130/evaluate.py"))["schedule"](BANKS / "final-bank.json")
    for arm, games in [("A", 4096), ("B", 8192)]:
        plan = dict(original, study=HERE.name, arm=arm, training_games=games, train_rounds=rounds[:games // 8],
                    reference_kl_coefficient=0., parent_sha256=original["parent_sha256"] if arm == "A" else scratch_sha256,
                    parent_step=original["parent_step"] if arm == "A" else 0,
                    evaluation_after_games=[g for g in MILESTONES if g <= games],
                    final_after_games=[g for g in (4096, 8192) if g <= games], final=final)
        del plan["chosen_comparison"]
        result[arm] = plan
    return result


def main():
    sys.path.insert(0, str(ROOT))
    import torch
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    original = read(ORIGINAL / "through-4096.json")
    parent = ROOT / "runs/ppo-smoke-20261128/parent.pt"
    if digest(parent) != original["parent_sha256"]:
        raise ValueError("imitation checkpoint differs")
    checkpoint = torch.load(parent, weights_only=True, map_location="cpu")
    if checkpoint["step"] != original["parent_step"]:
        raise ValueError("imitation step differs")
    extra = [read(p) for p in (ROOT / "runs/ppo-smoke-20261128/rollouts/manifest.json",
                               *EX.glob("v6-eval-*.json"))]
    extra.append([{"seed": r["seed"]} for r in read(BANKS / "data-contract.json")["matches"]])
    for arm in ("A", "B"):
        target = OUT / arm
        target.mkdir(exist_ok=True)
        start = target / "parent.pt"
        if arm == "A":
            if not start.exists():
                start.symlink_to(parent)
            if digest(start) != original["parent_sha256"]:
                raise ValueError("wrong imitation checkpoint")
        else:
            initialize(start, checkpoint, original["seed"])
    for arm, plan in plans(digest(OUT / "B/parent.pt"), extra).items():
        path = OUT / arm / "study.json"
        if path.exists() and read(path) != plan:
            raise ValueError("plan has changed")
        path.write_text(json.dumps(plan, separators=(",", ":")) + "\n")
        print(arm, plan["training_games"], digest(path), plan["parent_sha256"])


if __name__ == "__main__":
    main()
