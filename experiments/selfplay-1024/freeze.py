"""Freeze 512 new training games and two independent paired duel schedules."""
import hashlib
import json
from pathlib import Path
import random
import argparse

HERE = Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def build(workspace):
    EX = workspace / "experiments"
    RUN = workspace / "runs"
    banks = EX / "size-pilot-20261115"
    development = read(banks / "development-bank.json")["setups"]
    bots = read(EX / "ppo-bots-20261128/through-4096.json")
    pilot = EX / "ppo4096-followup-20261202/selfplay.json"
    transfer = EX / "selfplay-transfer-20261204/schedule.json"
    suites = read(transfer)["suites"]
    old = [*development, *read(banks / "final-bank.json")["setups"], *bots["evaluation"],
           *bots["chosen_comparison"]["fixtures"], *read(EX / "jev-state/schedule.json"),
           *read(EX / "ppo-smoke-20261128/schedule.json")]
    for batches in (bots["train_rounds"], read(pilot)["rounds"], suites.values()):
        old.extend(entry for batch in batches for entry in batch)
    previous = EX / "selfplay-512-20261204/schedule.json"
    stage2 = read(previous)
    for batch in [*stage2["rounds"], *stage2["suites"].values()]:
        old.extend(batch)
    taken = {r[k] for r in old for k in ("seed","policy_rng_seed","opponent_rng_seed") if k in r}
    taken.update(r["seed"] for r in read(banks/"data-contract.json")["matches"])
    taken.update(r["seed"] for p in EX.glob("v6-eval-*.json") for r in read(p))
    used = {(r["stage"], *sorted(r["legends"])) for r in old}
    stages = sorted({r["stage"] for r in development})
    fighters = sorted({f for r in development for f in r["legends"]})
    rng = random.Random("brawl-lab-extension-to-1024-v1")

    def pair(label, stage=None):
        while True:
            arena = stage or rng.choice(stages)
            heroes = rng.sample(fighters, 2)
            seed = rng.randrange(1, 2**31-5)
            key = (arena, *sorted(heroes))
            if key not in used and taken.isdisjoint(range(seed,seed+5)):
                break
        used.add(key)
        taken.update(range(seed,seed+5))
        return [dict(setup_id=label, seed=seed, stage=arena, legends=heroes, policy_slot=slot,
                     policy_rng_seed=seed+1+slot, opponent_rng_seed=seed+3+slot,
                     difficulty=[8,8], opponent_level=8, benchmark=HERE.name,
                     match_limit_ms=480000) for slot in (0,1)]

    rounds = [[entry for i in range(4) for entry in pair(f"sp1024-train-{n:02d}-{i}")]
              for n in range(65,129)]
    rng.shuffle(stages)
    def duel(label):
        return [entry for i in range(50)
                for entry in pair(f"sp1024-{label}-{i:02d}", stages[i % len(stages)])]

    head_to_head = duel("duel")
    against_ppo = duel("anchor")
    parent = RUN / "selfplay-512-20261204/update-64"
    receipt = read(parent / "complete.json")
    if (sha(parent / "policy.pt") != receipt["checkpoint_sha256"]
            or sha(parent / "optimizer.pt") != receipt["optimizer_sha256"]
            or (receipt["round"], receipt["checkpoint_step"]) != (576, 81212)
            or sha(parent / "complete.json") != "962cf6410ee69b0960ed70374d03783947100874924b9f3fc0d526fe5d671061"):
        raise ValueError("Previous endpoint differs from its sealed receipt")
    return dict(study=HERE.name, previous_plan=sha(previous), pilot_plan=sha(pilot),
                original_plan=sha(EX/"ppo-bots-20261128/through-4096.json"),
                parent_receipt=sha(parent/"complete.json"), parent=receipt["checkpoint_sha256"],
                optimizer=receipt["optimizer_sha256"], ppo=read(pilot)["checkpoint"]["checkpoint_sha256"],
                bank_schedule="e1eb62c34c0a7f65ec08023dfa422dc9192bb7d834f5e07ee90514319282ab7c",
                rounds=rounds, duel=head_to_head, anchor=against_ppo)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("workspace", type=Path, help="Original workspace containing the archived data")
    plan = build(parser.parse_args().workspace)
    out = HERE/"schedule.json"
    data = (json.dumps(plan, separators=(",", ":"))+"\n").encode()
    if out.exists() and out.read_bytes()!=data:
        raise ValueError("Frozen schedule differs")
    out.write_bytes(data)
    print(sha(out))
