"""Export the 1,000 evaluation scores from a local, audited recording archive."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def character(name):
    return "".join(c for c in name.lower() if c.isalnum())


def export(archive, destination):
    with (ROOT / "analysis/results/checkpoint-bank/matches.csv").open() as stream:
        columns = next(csv.reader(stream))
    results = {}
    for path in sorted((archive / "evaluation").glob("*/games/final-*/diagnostics/rolling/result.json")):
        suite = path.relative_to(archive / "evaluation").parts[0]
        arm = "selfplay1024" if suite.startswith("bank-") else suite
        for row in json.loads(path.read_bytes())["matches"]:
            slot = row["policy_slot"]
            key = arm, row["setup_id"], slot
            if (key in results or not row["complete"] or not row["benchmark_valid"]
                    or row["applied_match"] != 1):
                raise ValueError(f"Invalid evaluation game {key}")
            row.update(arm=arm, fighter=character(row["legends"][slot]),
                       opponent=character(row["legends"][1 - slot]),
                       stock_margin=row["stocks_taken"] - row["stocks_lost"],
                       net_damage=row["damage_dealt"] - row["damage_taken"])
            results[key] = {field: row[field] for field in columns}
    if len(results) != 1000:
        raise ValueError(f"Expected 1,000 games, got {len(results)}")
    with destination.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(results[key] for key in sorted(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.archive, args.destination)
