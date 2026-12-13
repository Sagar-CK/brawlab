"""Freeze independent endpoint comparisons without consulting their outcomes."""
import hashlib
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
EX = HERE.parent
BANKS = EX / "size-pilot-20261115"
PARENT = "28dbda1e9ee330798cc7a8ce34b11014996b0bd9ebee821161b5a5973e4da281"
CHILD = "e4f4af25c1a463acb5aaf64f2b35089d563af9e8bb07048b693eca7f6f49ad78"
PLATFORMS = ["SmallBlackguard", "SmallDragon", "SmallEnigma", "SmallRefineryDoors", "SmallTemple"]


def read(path):
    return json.loads(path.read_bytes())


def freeze():
    dev = read(BANKS / "development-bank.json")["setups"]
    previous = read(EX / "ppo-bots-20261128/through-4096.json")
    old = [*dev, *read(BANKS / "final-bank.json")["setups"], *previous["chosen_comparison"]["fixtures"],
           *previous["evaluation"], *read(EX / "jev-state/schedule.json"),
           *read(EX / "ppo-smoke-20261128/schedule.json")]
    for batches in (previous["train_rounds"], read(EX / "ppo4096-followup-20261202/selfplay.json")["rounds"]):
        old.extend(row for batch in batches for row in batch)
    seeds = {r[k] for r in old for k in ("seed", "policy_rng_seed", "opponent_rng_seed") if k in r}
    seeds.update(r["seed"] for r in read(BANKS / "data-contract.json")["matches"])
    seeds.update(r["seed"] for p in EX.glob("v6-eval-*.json") for r in read(p))
    used = {(r["stage"], *sorted(r["legends"])) for r in old}
    stages = sorted({r["stage"] for r in dev})
    fighters = sorted({f for r in dev for f in r["legends"]})
    rng = random.Random("brawl-frozen-transfer-20261204-v1")
    suites = {}
    for test, count, maps, level in [("duel", 50, stages, 8), ("dummy", 10, PLATFORMS, 1),
                                     ("chosen", 10, stages, 8)]:
        entries = []
        maps = maps.copy()
        rng.shuffle(maps)
        for i in range(count):
            stage = maps[i % len(maps)]
            while True:
                pair = rng.sample(fighters, 2)
                seed = rng.randrange(1, 2**31 - 5)
                key = (stage, *sorted(pair))
                if key not in used and seeds.isdisjoint(range(seed, seed + 5)):
                    break
            used.add(key)
            seeds.update(range(seed, seed + 5))
            for slot in (0, 1):
                row = dict(setup_id=f"transfer-{test}-{i:02}", seed=seed, stage=stage, legends=pair,
                           policy_slot=slot, policy_rng_seed=seed+1+slot, difficulty=[8, 8],
                           opponent_level=level, benchmark=HERE.name, match_limit_ms=480000)
                row["difficulty"][1-slot] = level
                if test == "duel":
                    row["opponent_rng_seed"] = seed+3+slot
                entries.append(row)
        suites[test] = entries
    return dict(study=HERE.name, parent=PARENT, child=CHILD, suites=suites,
                analysis="Match points (win=1, draw=0.5), net damage and stock margin. Resample complete "
                "setups with both slots for percentile 95% intervals. Duel points against 0.5. On each "
                "bot compare child minus parent on the exact same fixtures. Dummy stages are deliberately "
                "platform-heavy. Bot checks are exploratory. No training or checkpoint selection.")


if __name__ == "__main__":
    out = HERE / "schedule.json"
    body = json.dumps(freeze(), indent=2) + "\n"
    if out.exists() and out.read_text() != body:
        raise ValueError("Existing schedule differs")
    out.write_text(body)
    print(hashlib.sha256(body.encode()).hexdigest())
