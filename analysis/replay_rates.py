"""Pool published game and event counts by study, checkpoint, opponent, stage and rollout."""

import argparse
import csv
import gzip
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from analysis.arena_eval_utils import (
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    TIME_CAP_SECONDS,
    draw_setup_weights,
)
from analysis.move_variety import effective_moves
from analysis.replay_archive import OUT, PARENT, PPO_DEV, ROOT, write_csv
from analysis.replay_events import ATTACK_TYPES, TABLES

EVENTS = ("self_destructs", *ATTACK_TYPES, "weapon_pickups", "weapon_visits")
METRICS = (
    "win",
    "match_points",
    "clean_win",
    "close_game",
    "damage_dealt",
    "damage_taken",
    "net_damage",
    "stock_margin",
    "seconds",
)


def read_gzip(path):
    with gzip.open(path, "rt") as stream:
        yield from csv.DictReader(stream)


def joined(root, corpus):
    keyed = {}
    for row in read_gzip(root / f"{corpus}-events.csv.gz"):
        key = (row["recording"], row["slot"] if corpus == "teacher" else "")
        if key in keyed:
            raise ValueError(f"Duplicate event row: {key}")
        keyed[key] = row
    for row in read_gzip(root / (TABLES[corpus] + ".csv.gz")):
        if corpus == "teacher":
            row.update(
                phase="imitation demonstrations",
                suite="contracted teacher views",
                policy="Chosen reference",
                slot=row["policy_slot"],
                opponent=row["opponent_level"],
                round="",
                setup_id="",
                match_points={"win": 1, "draw": 0.5, "loss": 0}[row["outcome"]],
                win=int(row["outcome"] == "win"),
            )
        events = keyed.pop(
            (row["recording"], row["slot"] if corpus == "teacher" else "")
        )
        if row["slot"] and row["slot"] != events["slot"]:
            raise ValueError(f"Fighter slot mismatch: {row['recording']}")
        for key in EVENTS:
            row[key] = int(events[key]) if events[key] != "" else None
        for key in (*METRICS, "stocks_taken", "stocks_lost", "decision_median_ms"):
            row[key] = float(row[key]) if row[key] != "" else None
        yield row
    if keyed:
        raise ValueError("Event rows without a scored game")


def groups(rows):
    dev = json.loads(
        (ROOT / "experiments/history-32-20261124/schedule.json").read_bytes()
    )
    fixtures = {
        (r["setup_id"], str(r["policy_slot"]), str(r["seed"]), r["stage"]) for r in dev
    }
    subsets = defaultdict(list)
    for r in rows:
        suites = [r["suite"]]
        if (
            r["suite"] == "width confirmation"
            and (r["setup_id"], r["slot"], r["seed"], r["stage"]) in fixtures
        ):
            suites.append("development")
        for suite in suites:
            dims = [("all", "All"), ("opponent", r["opponent"]), ("stage", r["stage"])]
            if r["round"]:
                dims.append(("round", r["round"]))
            for dim, value in dims:
                subsets[r["phase"], suite, r["policy"], dim, value].append(r)
    return subsets


def divide(a, b):
    return a / b if b else None


def complete_pairs(rows):
    setups = Counter((r["setup_id"], r["slot"]) for r in rows)
    return all(
        k and slot in ("0", "1") and n == 1 and (k, str(1 - int(slot))) in setups
        for (k, slot), n in setups.items()
    )


def summary(rows):
    n = len(rows)
    result = {
        "games": n,
        "wins": sum(r["outcome"] == "win" for r in rows),
        "draws": sum(r["outcome"] == "draw" for r in rows),
        "losses": sum(r["outcome"] == "loss" for r in rows),
    }
    for metric in METRICS:
        result[metric] = sum(r[metric] for r in rows) / n
    result["time_limit_games"] = sum(r["seconds"] >= TIME_CAP_SECONDS for r in rows)
    result["time_limit_rate"] = result["time_limit_games"] / n
    kos = sum(r["stocks_taken"] for r in rows)
    result["stocks_taken"] = int(kos)
    result["damage_per_kill"] = divide(sum(r["damage_dealt"] for r in rows), kos)
    result["slot_gap"] = None
    if complete_pairs(rows):
        result["slot_gap"] = (
            2
            * sum(r["match_points"] * (1 if r["slot"] == "0" else -1) for r in rows)
            / n
        )
    times = [
        r["decision_median_ms"] for r in rows if r["decision_median_ms"] is not None
    ]
    result["timed_games"] = len(times)
    result["decision_ms"] = median(times) if len(times) == n else None
    sd = [r for r in rows if r["self_destructs"] is not None]
    deaths = int(sum(r["stocks_lost"] for r in sd))
    low = sum(r["self_destructs"] for r in sd)
    result.update(
        sd_games=len(sd),
        self_destructs=low,
        observed_lives_lost=deaths,
        self_destruct_share=divide(low, deaths),
        self_destructs_per_game=divide(low, len(sd)),
    )
    attacks = [r for r in rows if r[ATTACK_TYPES[0]] is not None]
    counts = np.array([sum(r[k] for r in attacks) for k in ATTACK_TYPES])
    pickups = [r for r in rows if r["weapon_visits"] is not None]
    visits, acquired = (
        sum(r[k] for r in pickups) for k in ("weapon_visits", "weapon_pickups")
    )
    result.update(
        move_games=len(attacks),
        attacks=int(counts.sum()),
        move_variety=float(effective_moves(counts)) if counts.sum() else None,
        weapon_games=len(pickups),
        weapon_visits=visits,
        weapon_pickups=acquired,
        weapon_pickup_rate=divide(acquired, visits),
    )
    return result


def metrics(arr):
    # Additive per-setup counts keep ratios weighted by their actual opportunities.
    d, kills, low, lost, visits, pickups, games, timeouts, gap = (
        arr[..., i] for i in range(9)
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            "damage_per_kill": d / kills,
            "self_destruct_share": low / lost,
            "self_destructs_per_game": low / games,
            "weapon_pickup_rate": pickups / visits,
            "time_limit_rate": timeouts / games,
            "slot_gap": gap / games,
            "move_variety": effective_moves(arr[..., 9:]),
        }


def paired(subsets, samples=BOOTSTRAP_SAMPLES):
    suites = {
        "development": [
            PARENT,
            *[f"ppo{n}" for n in PPO_DEV],
            "selfplay256",
            "selfplay512",
        ],
        "700-game bank": [PARENT, "ppo2048", "ppo4096"],
        "fresh Chosen": ["ppo2048", "ppo4096"],
        "platform Dummy": ["ppo4096", "selfplay256", "selfplay512"],
        "transfer Chosen": ["ppo4096", "selfplay256", "selfplay512"],
    }
    results = []
    for suite, policies in suites.items():
        for earlier, later in itertools.pairwise(policies):
            arrays = []
            identities = None
            for policy in (earlier, later):
                rows = subsets["evaluation", suite, policy, "all", "All"]
                assert complete_pairs(rows)
                keys = sorted(
                    (r["opponent"], r["setup_id"], r["slot"], r["seed"], r["stage"])
                    for r in rows
                )
                if identities is not None and keys != identities:
                    raise ValueError(f"Unmatched setups in {suite}/{policy}")
                identities = keys
                by_setup = defaultdict(list)
                for r in rows:
                    by_setup[r["opponent"], r["setup_id"]].append(
                        [
                            r["damage_dealt"],
                            r["stocks_taken"],
                            r["self_destructs"],
                            r["stocks_lost"],
                            r["weapon_visits"],
                            r["weapon_pickups"],
                            1,
                            r["seconds"] >= TIME_CAP_SECONDS,
                            2 * r["match_points"] * (1 if r["slot"] == "0" else -1),
                            *[r[k] for k in ATTACK_TYPES],
                        ]
                    )
                a = np.array([by_setup[k] for k in sorted(by_setup)], dtype=float).sum(
                    axis=1
                )
                if not np.isfinite(a).all():
                    raise ValueError(
                        f"Missing counts in paired comparison {suite}/{policy}"
                    )
                arrays.append(a)
            levels = defaultdict(list)
            for level, setup in sorted(by_setup):
                levels[level].append(setup)
            weights = draw_setup_weights(
                np.random.default_rng(BOOTSTRAP_SEED), levels, samples
            )
            before, after = [metrics(a.sum(axis=0)) for a in arrays]
            ldraw, rdraw = [metrics(weights @ a) for a in arrays]
            for k in before:
                draws = rdraw[k] - ldraw[k]
                valid = draws[np.isfinite(draws)]
                delta = after[k] - before[k]
                lo, hi = (
                    np.percentile(valid, [2.5, 97.5]) if len(valid) else (None, None)
                )
                results.append(
                    {
                        "suite": suite,
                        "earlier": earlier,
                        "later": later,
                        "games": len(rows),
                        "setups": len(by_setup),
                        "metric": k,
                        "difference": float(delta) if np.isfinite(delta) else None,
                        "low": lo,
                        "high": hi,
                        "finite_draws": len(valid),
                    }
                )
    return results


def fresh_duels(subsets, samples=BOOTSTRAP_SAMPLES):
    records = []
    for n in (256, 512):
        policy = f"selfplay{n}"
        rows = subsets["evaluation", f"fresh duel {n}", policy, "all", "All"]
        if len(rows) != 100 or not complete_pairs(rows):
            raise ValueError(f"Incomplete fresh duel for {policy}")
        setup = defaultdict(list)
        for row in rows:
            setup[row["setup_id"]].append(row)
        keys = sorted(setup)
        draws = np.random.default_rng(20261204).integers(
            len(keys), size=(samples, len(keys))
        )
        for name in ("match_points", "net_damage", "stock_margin"):
            values = np.array([np.mean([r[name] for r in setup[k]]) for k in keys])
            lo, hi = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
            records.append(
                {
                    "policy": policy,
                    "opponent": rows[0]["opponent"],
                    "games": len(rows),
                    "setups": len(keys),
                    "metric": name,
                    "per_game": values.mean(),
                    "low": lo,
                    "high": hi,
                }
            )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=TABLES, nargs="+")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    for corpus in args.corpus:
        subsets = groups(joined(args.out, corpus))
        records = [
            dict(phase=p, suite=s, policy=m, group_by=d, group=g, **summary(r))
            for (p, s, m, d, g), r in sorted(subsets.items())
        ]
        write_csv(args.out / f"{corpus}-rates.csv", records)
        if corpus == "study":
            write_csv(args.out / "paired-rates.csv", paired(subsets))
            write_csv(args.out / "fresh-duels.csv", fresh_duels(subsets))
        print(f"{corpus}: {len(records)} groups")


if __name__ == "__main__":
    main()
