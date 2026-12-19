"""Check both controls offline. Only --export reads local training and evaluation files."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import re

from freeze import OUT, ROOT, digest, plans, read

RESULTS = ROOT / "analysis/results/ppo-controls"
SCRATCH = "3e70c8a1af4d3798bc17b15644a18c895cc37a1f982baae50a1aee364e261a98"
PLAN = {"A": "2f14bd22e45c51f6d07a97442cf899f6d5adc81d5a83ac2db49c0e7218400e35",
        "B": "7507418074476adc3ff40e18cfa8359c0bd7d0ac4cf604c65b22f2e9287a5f27"}
POINTS = {"win": 1, "draw": 0.5, "loss": 0}
TRAIN = ("arm", "round", "games", "actions", "policy_updates", "parent_sha256",
         "checkpoint_sha256", "optimizer_sha256")
MATCH = ("arm", "training_games", "split", "setup_id", "policy_slot", "level", "stage",
         "fighter", "opponent", "seed", "match_points", "outcome", "stocks_taken",
         "stocks_lost", "stock_margin", "damage_dealt", "damage_taken", "net_damage", "seconds")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def evaluations(plan, games):
    if games in plan["evaluation_after_games"]:
        yield "dev", plan["evaluation"]
    if games in plan["final_after_games"]:
        yield "test", plan["final"]


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def export(plans_by_arm):
    """Export only the listed fields after checking receipts, weights and score archives."""
    training, matches = [], []
    for arm, plan in plans_by_arm.items():
        root = OUT / arm
        proof = read(root / "verified-results.json")
        check(digest(root / "study.json") == proof["plan_sha256"] == PLAN[arm], arm)
        check(digest(root / "parent.pt") == plan["parent_sha256"], arm)
        folders = [root / f"round-{i:02d}" for i in range(1, len(plan["train_rounds"]) + 1)]
        receipts = [read(f / "complete.json") for f in folders]
        check(fingerprint(receipts) == proof["receipt_digest"], f"{arm} receipts")
        for i, (folder, receipt) in enumerate(zip(folders, receipts, strict=True), 1):
            games = 8 * i
            check(receipt["plan_sha256"] == PLAN[arm], folder)
            training.append({k: receipt[k] for k in TRAIN})
            if i == 1 or games in plan["evaluation_after_games"]:
                for filename, field in (("policy.pt", "checkpoint_sha256"), ("optimizer.pt", "optimizer_sha256")):
                    check(digest(folder / filename) == receipt[field] == proof["pairs"][str(games)][field], folder)
            for split, schedule in evaluations(plan, games):
                for b in range(len(schedule) // 70):
                    name = "dev" if split == "dev" else f"final-{b + 1:02d}"
                    path = folder / f"{name}.json"
                    table = read(path)
                    check(fingerprint(table) == proof["worker_tables"][str(path.relative_to(root))], path)
                    check(digest(path.with_suffix(".tar")) == table["archive_sha256"], path)
                    check(table["checkpoint_sha256"] == receipt["checkpoint_sha256"], path)
                    for row in table["matches"]:
                        check(row["complete"] and row["benchmark_valid"] and row["applied_match"] == 1, path)
                        slot = row["policy_slot"]
                        names = ["".join(c for c in s.lower() if c.isalnum()) for s in row["legends"]]
                        match = dict(row, arm=arm, training_games=games, split=split,
                                     fighter=names[slot], opponent=names[1 - slot],
                                     stock_margin=row["stocks_taken"] - row["stocks_lost"],
                                     net_damage=row["damage_dealt"] - row["damage_taken"])
                        matches.append({k: match[k] for k in MATCH})
    matches.sort(key=lambda m: (m["arm"], m["training_games"], m["split"], m["setup_id"], m["policy_slot"]))
    verify(plans_by_arm, training, matches)
    RESULTS.mkdir(parents=True, exist_ok=True)
    for filename, fields, data in (("training.csv", TRAIN, training), ("matches.csv", MATCH, matches)):
        with (RESULTS / filename).open("w", newline="") as f:
            writer = csv.DictWriter(f, fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)


def verify(plans_by_arm, training, matches):
    """Compare every game to its scheduled setup and recompute the paper's counts."""
    steps = {(r["arm"], int(r["round"])): r for r in training}
    scores = {(r["arm"], int(r["training_games"]), r["split"], r["setup_id"], int(r["policy_slot"])): r
              for r in matches}
    check(len(steps) == len(training) and len(scores) == len(matches), "Duplicate round or game")
    summary = []
    for arm, plan in plans_by_arm.items():
        parent = plan["parent_sha256"]
        games = actions = 0
        for i, batch in enumerate(plan["train_rounds"], 1):
            r = steps.pop((arm, i))
            check(int(r["games"]) == len(batch) and r["parent_sha256"] == parent, (arm, i))
            check(int(r["actions"]) > 0 and int(r["policy_updates"]) > 0, (arm, i))
            parent = r["checkpoint_sha256"]
            check(all(re.fullmatch("[0-9a-f]{64}", h) for h in (parent, r["optimizer_sha256"])), (arm, i))
            games += len(batch)
            actions += int(r["actions"])
            for split, schedule in evaluations(plan, games):
                outcomes, hard = Counter(), Counter()
                for setup in schedule:
                    slot = setup["policy_slot"]
                    key = (arm, games, split, setup["setup_id"], slot)
                    m = scores.pop(key)
                    check((int(m["seed"]), m["stage"], int(m["level"]), m["fighter"], m["opponent"]) ==
                          (setup["seed"], setup["stage"], setup["opponent_level"],
                           setup["legends"][slot], setup["legends"][1 - slot]), key)
                    check(float(m["match_points"]) == POINTS[m["outcome"]], key)
                    check(int(m["stock_margin"]) == int(m["stocks_taken"]) - int(m["stocks_lost"]), key)
                    check(float(m["net_damage"]) == float(m["damage_dealt"]) - float(m["damage_taken"]), key)
                    outcomes[m["outcome"]] += 1
                    if int(m["level"]) >= 6:
                        hard[m["outcome"]] += 1
                if split == "test":
                    check(outcomes.total() == 700 and hard.total() == 300, (arm, games))
                    summary.append((arm, games, actions, outcomes["win"], outcomes["draw"], outcomes["loss"],
                                    hard["win"], hard["draw"], hard["loss"]))
    check(not steps and not scores, "Unscheduled round or game")
    return summary


def rows(name):
    with (RESULTS / name).open(newline="") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="Regenerate CSVs from the verified local runs")
    args = parser.parse_args()
    study = plans(SCRATCH)
    for arm, plan in study.items():
        raw = (json.dumps(plan, separators=(",", ":")) + "\n").encode()
        check(hashlib.sha256(raw).hexdigest() == PLAN[arm], f"Changed schedule for {arm}")
    if args.export:
        export(study)
    print("arm games actions wins draws losses hard_wins hard_draws hard_losses")
    for row in verify(study, rows("training.csv"), rows("matches.csv")):
        print(*row)


if __name__ == "__main__":
    main()
