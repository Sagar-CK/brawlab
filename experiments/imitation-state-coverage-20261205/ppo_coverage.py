"""Apply Figure 6's fixed Chosen reference to paired imitation and PPO test games."""
import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import coverage as fig6

RESULTS = fig6.ROOT / "analysis/results/state-coverage"
STUDY = "ppo4096-bank-followup-20261202"
CHECKPOINT = "28dbda1e9ee330798cc7a8ce34b11014996b0bd9ebee821161b5a5973e4da281"


def read_rows(name):
    with (RESULTS / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def extract():
    """Rebuild the training bins, reproduce each imitation row, then measure PPO."""
    index = fig6.expert_index()
    original = fig6.policies()
    games = fig6.policies(STUDY, "ppo4096", CHECKPOINT)
    groups = defaultdict(list)
    for row in read_rows("game-coverage.csv"):
        if row["arm"] == "imitation":
            groups[row["stage"], int(row["level"]), int(row["slot"])].append(row)
    out = []
    count = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, (key, rows) in enumerate(sorted(groups.items())):
            slot = key[2]
            refs = list(pool.map(fig6.sample, index[key, "train"][:40]))
            count += len(refs)
            if len(refs) < 10 or any(r["key"] != key for r in refs):
                raise ValueError(f"Incorrect expert group {key}")
            rare, cutoff = fig6.rare_bins(refs)
            im = [original[r["setup"]][slot] for r in rows]
            ppo = [games[r["setup"]][slot] for r in rows]
            for x, y in zip(im, ppo, strict=True):
                if any(x[3][k] != y[3][k] for k in ("level", "seed", "stage", "legends")):
                    raise ValueError(f"Different game setups for {x[3]['setup_id']}")
            for row, a, b in zip(rows, pool.map(fig6.sample, im), pool.map(fig6.sample, ppo), strict=True):
                if (a["key"] != key or b["key"] != key or a["hero"] != b["hero"] or a["hero"] != row["hero"]
                        or row["name"] != a["name"] or float(row["train_cutoff"]) != cutoff
                        or not np.array_equal(fig6.shares(a, rare), [float(row[k]) for k in fig6.SHARES])):
                    raise ValueError(f"Failed to reproduce {row['setup']} slot {slot}")
                out.append(dict(row, arm="ppo4096", name=b["name"], samples=int(b["bins"].sum()),
                                **dict(zip(fig6.SHARES, fig6.shares(b, rare)))))
            if i % 20 == 0:
                print(f"{i+1}/{len(groups)} groups, {len(out)} games", flush=True)
    if len(out) != 524 or count != 5440:
        raise ValueError("Unexpected sample size")
    with (RESULTS / "ppo4096-games.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, out[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)
    print(f"Verified 524 imitation rows and {count} reference recordings.")


def review():
    """Match by setup ID and fighter slot before resampling either policy."""
    reference = fig6.read(RESULTS / "review.json")
    expert = defaultdict(lambda: [[], []])
    imitation = {}
    ppo = {}
    for row in read_rows("game-coverage.csv") + read_rows("ppo4096-games.csv"):
        slot = int(row["slot"])
        if row["arm"] == "expert":
            expert[row["stage"], int(row["level"])][slot].append([float(row[k]) for k in fig6.SHARES])
            continue
        target = {"imitation": imitation, "ppo4096": ppo}[row["arm"]]
        key = row["setup"], slot
        if key in target:
            raise ValueError(f"Duplicate game {key}")
        target[key] = row
    if len(ppo) != 524 or ppo.keys() != imitation.keys():
        raise ValueError("Expected 524 matched games")

    by_group = defaultdict(set)
    for (setup, slot), row in imitation.items():
        other = ppo[setup, slot]
        if any(row[k] != other[k] for k in ("stage", "level", "hero", "train_cutoff")):
            raise ValueError(f"Mismatch for {setup} slot {slot}")
        by_group[row["stage"], int(row["level"])].add(setup)
    def values(arm, setups):
        return np.array([[[float(arm[s, v][k]) for k in fig6.SHARES] for v in (0, 1)]
                         for s in sorted(setups)])

    groups = {key: (values(imitation, setups), [np.array(x) for x in expert[key]], values(ppo, setups))
              for key, setups in by_group.items()}
    results = fig6.estimates(groups)
    summaries = [(results[k], reference[k]) for k in ("overall", "small_brawlhaven")]
    summaries.extend((v, reference["by_difficulty"][k]) for k, v in results["by_difficulty"].items())
    for extended, old in summaries:
        if any(extended[k] != v for k, v in old.items()):
            raise ValueError("Original Figure 6 statistics changed")
    # The paper's main win comparison uses Hard, Extreme and Chosen.
    hardest = [key for key in sorted(groups) if key[1] in (6, 7, 8)]
    results["hardest_three"] = fig6.summarize(hardest, groups, 111)
    if results["hardest_three"]["ppo4096_games"] != 300:
        raise ValueError("Expected 300 games against the three hardest bots")
    return {"bootstrap_samples": fig6.BOOTSTRAP_SAMPLES, "reference_games": 5440,
            "expert_games": reference["expert_games"], "checkpoint": CHECKPOINT,
            "samples": dict(reference["samples"], ppo4096=sum(int(r["samples"]) for r in ppo.values())),
            **results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--extract", action="store_true", help="Rebuild the PPO table from raw recordings.")
    mode.add_argument("--verify", action="store_true", help="Check published estimates without raw recordings.")
    args = parser.parse_args()
    if args.extract:
        extract()
    result = review()
    path = RESULTS / "ppo4096-review.json"
    if args.verify:
        if fig6.read(path) != result:
            raise ValueError("PPO estimates changed")
        print("Verified all Figure 6 and PPO results.")
    else:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(json.dumps(result["overall"], indent=2))
