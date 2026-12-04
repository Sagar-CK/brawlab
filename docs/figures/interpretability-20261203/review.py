"""Recompute the published estimates and intervals from the included counts.

Every interval resamples setups within each bot difficulty 10,000 times, keeping both fighter
slots, every checkpoint and every edited distance of a setup together.
"""
import csv
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TICKS_PER_MINUTE = 60 / .016
RESAMPLES = 10_000
# name -> (numerator, denominator, scale); "minutes" divides by alive time
MEASURES = {
    "attacks_landed_percent": ("attacks_landed", "attacks", 100),
    "attacks_within_300_percent": ("attacks_near", "attacks", 100),
    "airborne_percent": ("air_ticks", "alive_ticks", 100),
    "attacks_per_minute": ("attacks", "alive_ticks", TICKS_PER_MINUTE),
    "jumps_per_minute": ("jumps", "alive_ticks", TICKS_PER_MINUTE),
    "hits_taken_per_minute": ("hits", "alive_ticks", TICKS_PER_MINUTE),
    "hits_taken_per_airborne_minute": ("hits_air", "air_ticks", TICKS_PER_MINUTE),
    "hits_taken_per_grounded_minute": ("hits_ground", "ground_ticks", TICKS_PER_MINUTE),
    "excursions_per_minute": ("excursions", "alive_ticks", TICKS_PER_MINUTE),
    "excursions_lost_percent": ("excursions_lost", "excursions", 100),
    "weapon_pickups_percent": ("weapon_pickups", "weapon_visits", 100),
}


def read(name):
    with (HERE / name).open() as stream:
        return list(csv.DictReader(stream))


def interval(values):
    low, high = np.percentile(values, [2.5, 97.5])
    return [round(float(low), 3), round(float(high), 3)]


def draws(setups, rng):
    """Row indices for each resample: setups drawn with replacement inside each difficulty."""
    levels = np.array([int(s.split("-")[1]) for s in setups])
    groups = [np.flatnonzero(levels == level) for level in np.unique(levels)]
    return np.concatenate([rng.choice(group, (RESAMPLES, len(group))) for group in groups], 1)


def fights(population, rng):
    rows = read(f"fights-{population}.csv")
    setups = sorted({r["setup_id"] for r in rows})
    checkpoints = sorted({int(r["games"]) for r in rows})
    names = [n for n in rows[0] if n not in ("games", "setup_id", "policy_slot", "level")]
    total = np.zeros((len(setups), len(checkpoints), len(names)))
    for r in rows:
        total[setups.index(r["setup_id"]), checkpoints.index(int(r["games"]))] += [int(r[n]) for n in names]
    column = {n: total[..., i] for i, n in enumerate(names)}
    column["hits"] = column["hits_air"] + column["hits_ground"]
    column["ground_ticks"] = column["alive_ticks"] - column["air_ticks"]
    picks = draws(setups, rng)
    out = {"games_per_checkpoint": len(rows) // len(checkpoints), "setups": len(setups), "checkpoints": {}}
    for name, (top, bottom, scale) in MEASURES.items():
        point = scale * column[top].sum(0) / column[bottom].sum(0)
        sample = scale * column[top][picks].sum(1) / column[bottom][picks].sum(1)  # [resample, checkpoint]
        for i, games in enumerate(checkpoints):
            entry = out["checkpoints"].setdefault(str(games), {})
            entry[name] = dict(value=round(float(point[i]), 3), interval=interval(sample[:, i]))
            if i:
                entry[name]["change_from_imitation"] = dict(value=round(float(point[i] - point[0]), 3),
                                                             interval=interval(sample[:, i] - sample[:, 0]))
        if population == "bank":
            out["checkpoints"]["4096"][name]["change_from_2048"] = dict(
                value=round(float(point[2] - point[1]), 3), interval=interval(sample[:, 2] - sample[:, 1]))

    # Hits per minute if only the time in the air had changed: imitation's two rates, each checkpoint's air share.
    def reweighted(c):
        share = c["air_ticks"] / c["alive_ticks"]
        air, ground = (TICKS_PER_MINUTE * c[f"hits_{k}"][..., :1] / c[f"{k}_ticks"][..., :1] for k in ("air", "ground"))
        return share * air + (1 - share) * ground

    point = reweighted({n: v.sum(0) for n, v in column.items()})
    sample = reweighted({n: v[picks].sum(1) for n, v in column.items()})
    for i, games in enumerate(checkpoints):
        out["checkpoints"][str(games)]["hits_taken_per_minute_at_imitation_rates"] = dict(
            value=round(float(point[i]), 3), interval=interval(sample[:, i]))
    return out


def series(point, sample):
    """Values across checkpoints with their intervals, as three parallel lists."""
    low, high = np.percentile(sample, [2.5, 97.5], 0)
    return dict(value=np.round(point, 3).tolist(), low=np.round(low, 3).tolist(), high=np.round(high, 3).tolist())


def edits(name, groups, rng):
    rows, grouped = read(name), read(groups)
    setups = sorted({r["setup_id"] for r in rows})
    distances = sorted({r["distance"] for r in rows}, key=lambda d: (d != "recorded", int(d) if d != "recorded" else 0))
    picks = draws(setups, rng)

    def block(chosen, checkpoints, measures):
        """Percent per tick for one set of moments: [distance][measure] -> series over checkpoints."""
        total = np.zeros((len(setups), len(distances), len(checkpoints), 1 + len(measures)))
        for r in chosen:
            total[setups.index(r["setup_id"]), distances.index(r["distance"]), checkpoints.index(int(r["checkpoint"]))] += [
                int(r["moments"]), *(float(r[m]) for m in measures)]
        point = 100 * total[..., 1:].sum(0) / total[..., :1].sum(0)
        sample = 100 * total[picks][..., 1:].sum(1) / total[picks][..., :1].sum(1)  # [resample, distance, checkpoint, measure]
        out = {"moments": int(total[:, 0, 0, 0].sum()), "checkpoints": checkpoints}
        for m, measure in enumerate(measures):
            out[measure] = {distance: series(point[d, :, m], sample[:, d, :, m]) for d, distance in enumerate(distances)}
        return out, point, sample

    checkpoints = sorted({int(r["checkpoint"]) for r in rows})
    measures = ("attack", "jump", "attack_likely", "jump_likely")
    everything, point, sample = block(rows, checkpoints, measures)
    everything["games"] = len({(r["played_by"], r["setup_id"], r["policy_slot"]) for r in rows})
    near, far, last = distances.index("100"), distances.index("800"), len(checkpoints) - 1
    for m, measure in enumerate(measures[:2]):
        everything[measure]["ratio_last_to_imitation"] = {
            distances[d]: dict(value=round(float(point[d, last, m] / point[d, 0, m]), 3),
                               interval=interval(sample[:, d, last, m] / sample[:, d, 0, m])) for d in (near, far)}
        everything[measure]["ratio_100_to_800"] = {
            str(checkpoints[c]): dict(value=round(float(point[near, c, m] / point[far, c, m]), 3),
                                      interval=interval(sample[:, near, c, m] / sample[:, far, c, m])) for c in (0, last)}
    out = {"setups": len(setups), "percent_per_tick": {"all moments": everything}}
    for source in sorted({r["played_by"] for r in rows}, key=int):
        own = [r for r in rows if r["played_by"] == source]
        out["percent_per_tick"][f"moments from games played by {source}"] = block(own, checkpoints, measures[:2])[0]
    kept = sorted({int(r["checkpoint"]) for r in grouped})
    names = {("recorded_from", "0"): "moments recorded within 300 units", ("recorded_from", "300"): "moments recorded 300 to 600 units",
             ("recorded_from", "600"): "moments recorded beyond 600 units", ("held", "toward"): "moments holding a direction toward the opponent",
             ("held", "away"): "moments holding a direction away from the opponent", ("held", "none"): "moments holding no direction"}
    for (grouping, group), label in names.items():
        own = [r for r in grouped if r["grouping"] == grouping and r["group"] == group]
        out["percent_per_tick"][label] = block(own, kept, ("attack", "jump"))[0]
    return out


def recorded(rng):
    """Unedited recordings: press probability over every tick where the press would be new."""
    rows = read("recorded.csv")
    setups = sorted({r["setup_id"] for r in rows})
    checkpoints = sorted({int(r["checkpoint"]) for r in rows})
    sources = sorted({r["played_by"] for r in rows}, key=int)
    bands = {"0": "within 300 units", "300": "300 to 600 units", "600": "beyond 600 units"}
    groups = {**{label: [band] for band, label in bands.items()}, "any distance": list(bands)}
    picks = draws(setups, rng)
    alive = sum(int(r["alive_ticks"]) for r in read("fights-development.csv") if r["games"] in sources)
    rule = sum(int(r["edit_rule_ticks"]) for r in rows if int(r["checkpoint"]) == checkpoints[0])
    out = {"setups": len(setups), "sources": [int(s) for s in sources],
           "edit_rule": dict(ticks=rule, alive_ticks=alive, percent=round(100 * rule / alive, 2)), "percent_per_tick": {}}
    chosen = {"all games": rows, **{f"games played by {s}": [r for r in rows if r["played_by"] == s] for s in sources}}
    for label, own in chosen.items():
        for state in ("grounded", "airborne"):
            block = out["percent_per_tick"][f"{label}, fighter {state}"] = {"checkpoints": checkpoints}
            for button in ("attack", "jump"):
                total = np.zeros((len(setups), len(bands), len(checkpoints), 2))
                for r in own:
                    if r["fighter"] == state:
                        total[setups.index(r["setup_id"]), list(bands).index(r["recorded_from"]),
                              checkpoints.index(int(r["checkpoint"]))] += [float(r[button]), int(r[f"{button}_ticks"])]
                block[button] = {}
                for group, members in groups.items():
                    part = total[:, [list(bands).index(band) for band in members]].sum(1)
                    point = 100 * part[..., 0].sum(0) / part[..., 1].sum(0)
                    sample = 100 * part[picks][..., 0].sum(1) / part[picks][..., 1].sum(1)  # [resample, checkpoint]
                    block[button][group] = dict(ticks=int(part[:, 0, 1].sum()), **series(point, sample),
                                                ratio_last_to_imitation=dict(
                                                    value=round(float(point[-1] / point[0]), 3),
                                                    interval=interval(sample[:, -1] / sample[:, 0])))
    return out


def main():
    rng = np.random.default_rng(20261203)
    review = {"fights": {population: fights(population, rng) for population in ("development", "bank")}}
    for name, table, groups in (("edited_inputs", "edits.csv", "edit-groups.csv"),
                                ("edited_inputs_bank", "edits-bank.csv", "edit-groups-bank.csv")):
        if (HERE / table).exists():
            review[name] = edits(table, groups, rng)
    if (HERE / "recorded.csv").exists():
        review["recorded_inputs"] = recorded(rng)
    if (HERE / "audit.json").exists():
        review["audit"] = json.loads((HERE / "audit.json").read_bytes())
    text = json.dumps(review, indent=1)
    text = re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda m: "[" + re.sub(r"\s+", " ", m.group(1)) + "]", text)  # lists on one line
    (HERE / "review.json").write_text(text + "\n")


if __name__ == "__main__":
    main()
