"""Freeze fresh training fixtures before collecting the first round."""
import hashlib
import json
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
PILOT = EXPERIMENTS / "size-pilot-20261115"


def read(p):
    return json.loads(p.read_bytes())


def freeze(extend=False, *, long_run=False, through_2048=False, through_4096=False):
    through_2048 = through_2048 or through_4096
    long_run = long_run or through_2048
    rng = random.Random(20261128)
    banks = [e for bank in ("development-bank.json", "final-bank.json") for e in read(PILOT / bank)["setups"]]
    used = {e[k] for e in banks for k in ("seed", "policy_rng_seed")}
    used.update(r["seed"] for r in read(PILOT / "data-contract.json")["matches"])
    for f in EXPERIMENTS.glob("v6-eval-*.json"):
        used.update(e["seed"] for e in read(f))
    smoke = read(EXPERIMENTS / "ppo-smoke-20261128/schedule.json")
    used.update(e[k] for e in smoke for k in ("seed", "policy_rng_seed"))
    pairs = {(e["stage"], *sorted(e["legends"])) for e in [*banks, *smoke]}
    # Use known game assets and draw new combinations from the development roster.
    dev = read(PILOT / "development-bank.json")["setups"]
    stages = sorted({e["stage"] for e in dev})
    fighters = sorted({v for e in dev for v in e["legends"]})
    rounds = []
    total_rounds = 512 if through_4096 else 256 if through_2048 else 128 if long_run else 32 if extend else 4
    for n in range(1, total_rounds + 1):
        rows = []
        for level in (5, 6, 7, 8):
            while True:
                seed = rng.randrange(1, 2**31-2)
                stage, legends = rng.choice(stages), rng.sample(fighters, 2)
                matchup = (stage, *sorted(legends))
                if matchup not in pairs and used.isdisjoint((seed, seed+1)):
                    break
            used.update((seed, seed+1)); pairs.add(matchup)
            for slot in (0, 1):
                rows.append(dict(setup_id=f"ppo-train-{n}-{level}", seed=seed, stage=stage, legends=legends,
                                 opponent_level=level, policy_slot=slot, policy_rng_seed=seed+slot,
                                 difficulty=[level, 8] if slot else [8, level],
                                 benchmark=HERE.name, match_limit_ms=480000))
        rounds.append(rows)
    frozen = EXPERIMENTS / "history-32-20261124/schedule.json"
    settings = dict(study=HERE.name, parent_sha256="b23cb18ea5281dbc80f32ed99eca93cdd31e29408645d51f7d99ecafdc15d9c9",
                    parent_step=54573, train_rounds=rounds, evaluation=read(frozen),
                    evaluation_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(), seed=101,
                    learning_rate=1e-5, epochs=2, windows_per_minibatch=32, scored_ticks_per_window=128,
                    max_policy_steps_per_round=64, behavior_kl_stop=0.01, reference_kl_coefficient=0.02,
                    gpu_seconds_limit_per_round=600)
    if extend or long_run:
        pilot = read(HERE / "study.json")
        if {**settings, "train_rounds": rounds[:4]} != pilot:
            raise ValueError("continuation changed the original pilot")
        settings["evaluation_after_games"] = [32, 128, 256]
        settings["training_games"] = 256
        settings["evaluation_games_per_checkpoint"] = 70
    if long_run:
        previous = read(HERE / "extension.json")
        if {**settings, "train_rounds": rounds[:32]} != previous:
            raise ValueError("first 256 games differ from the published run")
        settings["evaluation_after_games"] += [512, 1024]
        settings["training_games"] = 1024
    if through_2048:
        previous = read(HERE / "through-1024.json")
        if {**settings, "train_rounds": rounds[:128]} != previous:
            raise ValueError("first 1,024 games or the development evaluation changed")
        settings["evaluation_after_games"].append(2048)
        settings["training_games"] = 2048
    if through_4096:
        previous = read(HERE / "through-2048.json")
        if {**settings, "train_rounds": rounds[:256]} != previous:
            raise ValueError("2,048-game parent fixtures or settings changed")
        settings["training_games"] = 4096
        # The completed development series stays frozen. This follow-up uses a new Chosen bank.
        opponents = []
        for setup in range(50):
            while True:
                seed = rng.randrange(1, 2**31-2)
                stage, legends = rng.choice(stages), rng.sample(fighters, 2)
                matchup = (stage, *sorted(legends))
                if matchup not in pairs and used.isdisjoint((seed, seed+1)):
                    break
            used.update((seed, seed+1))
            pairs.add(matchup)
            for slot in (0, 1) if setup % 2 == 0 else (1, 0):
                opponents.append(dict(setup_id=f"chosen-followup-{setup:02d}", seed=seed, stage=stage,
                                      legends=legends, opponent_level=8, policy_slot=slot,
                                      policy_rng_seed=seed+slot, difficulty=[8, 8],
                                      benchmark="chosen-followup-20261201", match_limit_ms=480000))
        settings["chosen_comparison"] = dict(training_games=[2048, 4096], fixtures=opponents)
    target = HERE / ("through-4096.json" if through_4096 else "through-2048.json" if through_2048 else "through-1024.json" if long_run else "extension.json" if extend else "study.json")
    contents = json.dumps(settings, indent=2) + "\n"
    if through_4096 and target.exists() and target.read_text() != contents:
        raise ValueError("Existing follow-up plan differs")
    target.write_text(contents)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--extend", action="store_true")
    parser.add_argument("--through-1024", action="store_true")
    parser.add_argument("--through-2048", action="store_true")
    parser.add_argument("--through-4096", action="store_true")
    args = parser.parse_args()
    freeze(args.extend, long_run=args.through_1024, through_2048=args.through_2048, through_4096=args.through_4096)
