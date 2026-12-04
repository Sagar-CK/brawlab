"""List the accepted archived games that this study reads, after checking each against its records.

development: 70 fixtures (7 bot levels x 5 setups x 2 fighter slots) played by imitation and by
PPO after 32, 128, 256, 512, 1,024 and 2,048 training games.
bank: the 700-game seven-level bank played by imitation, PPO 2,048 and PPO 4,096.
"""
from __future__ import annotations

import csv
import json
from collections import Counter

import numpy as np

from common import BANK_ARMS, CACHE, CHECKPOINTS, DEVELOPMENT_PHASES, REPO, RUNS

KEEP = ("setup_id", "policy_slot", "level", "outcome", "seconds", "damage_dealt", "damage_taken",
        "stocks_taken", "stocks_lost", "self_destructs")


def entry(games, row, folder):
    assert row["benchmark_valid"] and row["complete"] and row["applied_match"] == 1 and not row["setup_checks"]
    header = folder / "matches" / row["file"]
    recording = folder / "parity-recordings" / header.with_suffix(".npz").name
    sidecar = header.with_suffix(".policy.npz")
    assert header.exists() and recording.exists() and sidecar.exists(), header
    with np.load(sidecar, allow_pickle=False) as side:
        meta = json.loads(str(side["meta"]))
    # The policy that played must be the checkpoint we attribute the game to, sampling at temperature 1.
    assert meta["step"] == CHECKPOINTS[games][1] and meta["mode"] == "sample" and meta["temperature"] == 1.0
    return dict(games=games, **{k: row[k] for k in KEEP}, points=row["match_points"],
                sampling_seed=meta["sampling_seed"], header=str(header.relative_to(RUNS)),
                recording=str(recording.relative_to(RUNS)), sidecar=str(sidecar.relative_to(RUNS)))


def development():
    study = json.loads((REPO / "experiments/ppo-bots-20261128/study.json").read_bytes())
    fixtures = {(f["setup_id"], f["policy_slot"]): f for f in study["evaluation"]}
    sources = [(0, sorted((RUNS / "entity-32-20261124").glob("diagnostics/adaptive-entity-*/result.json")))]
    sources += [(games, sorted(result for folder in sorted((RUNS / "ppo-bots-20261128").glob(f"{phase}-[0-9][0-9]"))
                               for result in folder.glob("diagnostics/*/result.json")))
                for games, phase in DEVELOPMENT_PHASES.items()]
    index = []
    for games, results in sources:
        for result in results:
            expected = {row["file"]: row for row in json.loads(result.read_bytes())["matches"]}
            for parity in sorted(result.parent.glob("*/input-parity.json")):
                for check in json.loads(parity.read_bytes()):
                    # Live model inputs equalled the inputs rebuilt from the recording on every checked tick.
                    assert not check["errors"] and max(check["max_abs_by_feature"].values()) == 0
                    index.append(entry(games, expected.pop(check["file"]), parity.parent))
            assert not expected, result
    for games in (0, *DEVELOPMENT_PHASES):
        rows = [g for g in index if g["games"] == games]
        assert {(g["setup_id"], g["policy_slot"]) for g in rows} == set(fixtures) and len(rows) == 70
        for g in rows:
            assert g["sampling_seed"] == fixtures[g["setup_id"], g["policy_slot"]]["policy_rng_seed"]
    return index


def bank():
    index = []
    for run in ("final-test-20261130", "ppo4096-bank-followup-20261202"):
        for accepted in sorted((RUNS / run).glob("**/accepted.json")):
            games = BANK_ARMS[next(part for part in accepted.parts if part in BANK_ARMS)]
            record = json.loads(accepted.read_bytes())
            assert record["checkpoint"] == CHECKPOINTS[games][2], accepted
            index.append(entry(games, record["row"], accepted.parent))
    published = {}
    for name in ("final-test-20261130/matches.csv", "reopened-bank/ppo4096-matches.csv"):
        with (REPO / "docs/figures" / name).open() as stream:
            for row in csv.DictReader(stream):
                published[BANK_ARMS[row.get("arm", "ppo4096")], row["setup_id"], int(row["policy_slot"])] = row
    for g in index:
        row = published.pop((g["games"], g["setup_id"], g["policy_slot"]))
        assert row["outcome"] == g["outcome"] and abs(float(row["damage_dealt"]) - g["damage_dealt"]) < 1e-6
    assert not published and Counter(g["games"] for g in index) == {0: 700, 2048: 700, 4096: 700}
    return index


def main():
    if not __debug__:
        raise RuntimeError("The index checks require enabled assertions")
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, build in (("development", development), ("bank", bank)):
        index = build()
        (CACHE / f"{name}.json").write_text(json.dumps(index, indent=1) + "\n")
        for games, count in sorted(Counter(g["games"] for g in index).items()):
            rows = [g for g in index if g["games"] == games]
            print(f"{name:12} {games:5} games {count:4}  points {sum(g['points'] for g in rows):6.1f}  "
                  f"hours {sum(g['seconds'] for g in rows) / 3600:5.1f}")


if __name__ == "__main__":
    main()
