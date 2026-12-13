"""Audit the new recordings and compare six frozen policies on the same fixtures."""
import csv
import hashlib
import json
from pathlib import Path
import sys

from study import ARM, ROOT

sys.path.insert(0, str(ROOT.parent / "final-test-20261130"))
from evaluate import LEVELS, schedule
from report import NAMES, audit, compare

REPO = ROOT.parents[1]
LOCAL = REPO / "runs" / ROOT.name
ARMS = ("imitation", "ppo2048", "ppo3072", "ppo4096", "selfplay256", "selfplay512")
COMPARISONS = (
    ("ppo4096", "imitation"),
    ("ppo4096", "ppo2048"),
    ("ppo3072", "ppo4096"),
    ("selfplay256", "ppo4096"),
    ("selfplay512", "selfplay256"),
    ("selfplay512", "ppo4096"),
)
ARCHIVED_SCORES = (
    ("final-test-20261130/matches.csv", None,
     "7f663836f89e471f24e265dcb885b62849ecfa65a92223cf5131dff52a2c6abe"),
    ("ppo4096-bank/ppo4096-matches.csv", "ppo4096",
     "70a8a688a3c0432e2910b51db0cdfcaeace76e067cd63be161a22b436a1bb322"),
)
MEANS = ("damage_dealt", "damage_taken", "net_damage", "stock_margin")
FIELDS = (
    "arm", "setup_id", "policy_slot", "level", "stage", "fighter", "opponent",
    "seed", "match_points", "outcome", "stocks_taken", "stocks_lost",
    "stock_margin", "damage_dealt", "damage_taken", "net_damage", "seconds",
)


def archived_scores():
    for filename, single_arm, digest in ARCHIVED_SCORES:
        path = REPO / "docs/figures" / filename
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                row["arm"] = single_arm or row["arm"]
                for field in ("level", "policy_slot", "seed", "stocks_taken", "stocks_lost"):
                    row[field] = int(row[field])
                for field in ("damage_dealt", "damage_taken", "match_points", "seconds"):
                    row[field] = float(row[field])
                row["stock_margin"] = row["stocks_taken"] - row["stocks_lost"]
                row["net_damage"] = row["damage_dealt"] - row["damage_taken"]
                yield row


def summarize_games(rows):
    games = len(rows)
    return {
        "games": games,
        "points": sum(r["match_points"] for r in rows),
        **{outcome: sum(r["outcome"] == outcome for r in rows)
           for outcome in ("win", "draw", "loss")},
        **{metric: sum(r[metric] for r in rows) / games for metric in MEANS},
    }


def main():
    if not __debug__:
        raise RuntimeError("The raw recording audit requires assertions enabled")
    entries = schedule(ROOT.parent / "size-pilot-20261115/final-bank.json")
    records = audit(entries, arms=ARM, run=LOCAL)
    for row in archived_scores():
        key = (row["arm"], row["setup_id"], row["policy_slot"])
        assert key not in records, key
        records[key] = row

    assert len(records) == len(ARMS) * len(entries) == 4200
    for entry in entries:
        slot = entry["policy_slot"]
        for arm in ARMS:
            row = records[arm, entry["setup_id"], slot]
            assert (row["seed"], row["level"]) == (entry["seed"], entry["opponent_level"])
            row.update(stage=entry["stage"], fighter=entry["legends"][slot],
                       opponent=entry["legends"][1 - slot])

    groups = {"All": LEVELS, "Hard through Chosen": (6, 7, 8)}
    groups.update({NAMES[level]: (level,) for level in LEVELS})
    results = {}
    for name, levels in groups.items():
        results[name] = {
            "scores": {
                arm: summarize_games([r for r in records.values()
                                      if r["arm"] == arm and r["level"] in levels])
                for arm in ARMS
            },
            "differences": {
                f"{later} minus {earlier}": compare(records, levels, endpoint=later, reference=earlier)
                for later, earlier in COMPARISONS
            },
        }
    matches = LOCAL / "matches.csv"
    review = LOCAL / "paired-review.json"
    with matches.with_suffix(".tmp").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records[key] for key in sorted(records))
    matches.with_suffix(".tmp").replace(matches)
    review.with_suffix(".tmp").write_text(json.dumps(results, indent=2) + "\n")
    review.with_suffix(".tmp").replace(review)
    print(json.dumps(results["All"], indent=2))


if __name__ == "__main__":
    main()
