"""Freeze the second self-play block and an independent head-to-head schedule."""
import hashlib
import json
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
EX = HERE.parent
RUN = EX.parent / "runs"

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def build():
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
    taken = {r[k] for r in old for k in ("seed","policy_rng_seed","opponent_rng_seed") if k in r}
    taken.update(r["seed"] for r in read(banks/"data-contract.json")["matches"])
    taken.update(r["seed"] for p in EX.glob("v6-eval-*.json") for r in read(p))
    used = {(r["stage"], *sorted(r["legends"])) for r in old}
    stages = sorted({r["stage"] for r in development})
    fighters = sorted({f for r in development for f in r["legends"]})
    rng = random.Random("brawl-second-frozen-selfplay-512-v1")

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

    rounds = [[entry for i in range(4) for entry in pair(f"sp512-train-{n:02d}-{i}")]
              for n in range(33,65)]
    rng.shuffle(stages)
    duel = [entry for i in range(50) for entry in pair(f"sp512-duel-{i:02d}", stages[i%len(stages)])]
    parent = RUN / "selfplay-256-20261203/update-32"
    receipt = read(parent/"complete.json")
    assert sha(parent/"policy.pt")==receipt["checkpoint_sha256"] and sha(parent/"optimizer.pt")==receipt["optimizer_sha256"]
    assert receipt["round"]==544 and receipt["checkpoint_step"]==79574
    return dict(study=HERE.name, previous_selfplay_sha256=sha(pilot), previous_transfer_sha256=sha(transfer),
                parent_receipt=sha(parent/"complete.json"), parent=receipt["checkpoint_sha256"],
                optimizer=receipt["optimizer_sha256"], rounds=rounds,
                suites=dict(duel=duel, dummy=suites["dummy"], chosen=suites["chosen"], development=bots["evaluation"]))

if __name__=="__main__":
    out=HERE/"schedule.json"
    data=(json.dumps(build(),indent=2)+"\n").encode()
    if out.exists() and out.read_bytes()!=data:
        raise ValueError("Frozen plan differs")
    out.write_bytes(data)
    print(sha(out))
