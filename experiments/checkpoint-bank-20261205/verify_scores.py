"""Reproduce the six-policy comparison from the published game scores."""
import csv
import json

from results import ARMS, COMPARISONS, LEVELS, NAMES, REPO, compare, schedule, summarize_games


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    directory = REPO / "analysis/results/checkpoint-bank"
    fixtures = schedule(REPO / "experiments/size-pilot-20261115/final-bank.json")
    records = {}
    with (directory / "matches.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            for field in ("policy_slot", "level", "seed", "stocks_taken", "stocks_lost", "stock_margin"):
                row[field] = int(row[field])
            for field in ("match_points", "damage_dealt", "damage_taken", "net_damage"):
                row[field] = float(row[field])
            key = (row["arm"], row["setup_id"], row["policy_slot"])
            assert key not in records, key
            assert row["match_points"] == {"win": 1, "draw": 0.5, "loss": 0}[row["outcome"]]
            assert row["stock_margin"] == row["stocks_taken"] - row["stocks_lost"]
            assert row["net_damage"] == row["damage_dealt"] - row["damage_taken"]
            records[key] = row

    assert len(records) == len(ARMS) * len(fixtures) == 4200
    for fixture in fixtures:
        slot = fixture["policy_slot"]
        for arm in ARMS:
            row = records[arm, fixture["setup_id"], slot]
            assert (row["seed"], row["level"], row["stage"]) == (
                fixture["seed"], fixture["opponent_level"], fixture["stage"]
            )
            assert [row["fighter"], row["opponent"]] == [fixture["legends"][slot], fixture["legends"][1 - slot]]

    published = json.loads((directory / "paired-review.json").read_bytes())
    groups = {"All": LEVELS, "Hard through Chosen": (6, 7, 8), **{name: (level,) for level, name in NAMES.items()}}
    assert published.keys() == groups.keys()
    for name, levels in groups.items():
        for arm in ARMS:
            rows = [r for r in records.values() if r["arm"] == arm and r["level"] in levels]
            scores = summarize_games(rows)
            for metric, value in scores.items():
                # Source archives and the CSV sum the same floats in different orders.
                assert abs(published[name]["scores"][arm][metric] - value) < 1e-9, (name, arm, metric)
        for later, earlier in COMPARISONS:
            changes = compare(records, levels, endpoint=later, reference=earlier)
            assert published[name]["differences"][f"{later} minus {earlier}"] == changes
    print("Verified 4,200 scores and all 162 paired 95% intervals.")


if __name__ == "__main__":
    main()
