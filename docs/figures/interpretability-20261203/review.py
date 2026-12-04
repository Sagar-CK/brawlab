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
TYPES = ("neutral_light", "side_light", "down_light", "neutral_air", "side_air", "down_air", "recovery",
         "ground_pound", "signature")
SEQUENCES = {
    **{f"{kind}_per_minute": (kind, "alive_ticks", TICKS_PER_MINUTE) for kind in TYPES},
    **{f"{kind}_landed_percent": (f"{kind}_landed", kind, 100) for kind in TYPES},
    "follow_ups_percent": ("follow_ups_40", "landed", 100),
    "follow_ups_within_30_ticks_percent": ("follow_ups_30", "landed", 100),
    "follow_ups_within_60_ticks_percent": ("follow_ups_60", "landed", 100),
    "strings_per_minute": ("strings", "alive_ticks", TICKS_PER_MINUTE),
    "attacks_per_string": ("landed", "strings", 1),
    "damage_per_string": ("damage", "strings", 1),
    "strings_of_3_per_game": ("strings_of_3", "games", 1),
    "off_stage_hits_per_game": ("off_stage_hits", "games", 1),
    "off_stage_hits_percent": ("off_stage_hits", "landed", 100),
    "opponent_knocked_off_per_game": ("opponent_knocked_trips", "games", 1),
    "opponent_knocked_off_lost_percent": ("opponent_knocked_trips_lost", "opponent_knocked_trips", 100),
    "lives_taken_per_game": ("lives_taken", "games", 1),
    "launches_per_game": ("launches", "games", 1),
    "launches_by_follow_up_percent": ("launches_follow_up", "launches", 100),
    "launches_off_stage_percent": ("launches_off_stage", "launches", 100),
    "opponent_attacks_landed_percent": ("opponent_landed", "opponent_attacks", 100),
    "threats_per_minute": ("threats", "alive_ticks", TICKS_PER_MINUTE),
    "threats_hit_percent": ("threats_hit", "threats", 100),
    "threats_dodged_percent": ("threats_dodged", "threats", 100),
    "hit_when_dodged_percent": ("threats_dodged_hit", "threats_dodged", 100),
    "hit_when_not_dodged_percent": ("threats_undodged_hit", "threats_undodged", 100),
    "clean_dodges_answered_percent": ("threats_answered", "clean_dodges", 100),
    "clean_dodges_answered_by_chance_percent": ("threats_answered_by_chance", "clean_dodges", 100),
    "undodged_misses_answered_percent": ("threats_missed_undodged_answered", "undodged_misses", 100),
    "undodged_misses_answered_by_chance_percent": ("threats_missed_undodged_by_chance", "undodged_misses", 100),
    "knocked_off_per_game": ("knocked_trips", "games", 1),
    "knocked_off_lost_percent": ("knocked_trips_lost", "knocked_trips", 100),
    "trips_below_per_game": ("trips_below", "games", 1),
    "trips_below_returned_percent": ("trips_below_returned", "trips_below", 100),
    "lives_lost_per_game": ("lives_lost", "games", 1),
    "lives_lost_below_per_game": ("fell", "games", 1),
    "lives_lost_elsewhere_per_game": ("launched", "games", 1),
    "self_destructs_per_game": ("self_destructs", "games", 1),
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


def totals(rows, setups, checkpoints):
    """Per-setup sums of every count, as arrays [setup, checkpoint], with the number of games."""
    names = [n for n in rows[0] if n not in ("games", "setup_id", "policy_slot", "level")]
    total = np.zeros((len(setups), len(checkpoints), 1 + len(names)))
    for r in rows:
        total[setups.index(r["setup_id"]), checkpoints.index(int(r["games"]))] += [1, *(float(r[n]) for n in names)]
    return {n: total[..., i] for i, n in enumerate(["games", *names])}


def estimates(out, measures, column, picks, checkpoints, population):
    """Each measure at each checkpoint, its change from imitation and, in the bank, from PPO 2,048."""
    for name, (top, bottom, scale) in measures.items():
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


def fights(population, rng):
    rows = read(f"fights-{population}.csv")
    setups = sorted({r["setup_id"] for r in rows})
    checkpoints = sorted({int(r["games"]) for r in rows})
    column = totals(rows, setups, checkpoints)
    column["hits"] = column["hits_air"] + column["hits_ground"]
    column["ground_ticks"] = column["alive_ticks"] - column["air_ticks"]
    picks = draws(setups, rng)
    out = {"games_per_checkpoint": len(rows) // len(checkpoints), "setups": len(setups), "checkpoints": {}}
    estimates(out, MEASURES, column, picks, checkpoints, population)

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


def sequences(population, rng):
    """Strings, off-stage hits, launches, dodges and returns in the games each checkpoint played."""
    rows, alive = read(f"skills-{population}.csv"), read(f"fights-{population}.csv")
    setups = sorted({r["setup_id"] for r in rows})
    checkpoints = sorted({int(r["games"]) for r in rows})
    column = totals(rows, setups, checkpoints)
    column["alive_ticks"] = totals(alive, setups, checkpoints)["alive_ticks"]
    column["landed"] = sum(column[f"{kind}_landed"] for kind in (*TYPES, "other"))
    column["strings"] = column["landed"] - column["follow_ups_40"]
    column["threats_undodged"] = column["threats"] - column["threats_dodged"]
    column["threats_undodged_hit"] = column["threats_hit"] - column["threats_dodged_hit"]
    column["clean_dodges"] = column["threats_dodged"] - column["threats_dodged_hit"]
    column["undodged_misses"] = column["threats_undodged"] - column["threats_undodged_hit"]
    column["trips_below_returned"] = column["trips_below"] - column["trips_below_lost"]
    column["fell"] = column["knocked_trips_fell"] + column["own_trips_fell"]
    column["launched"] = column["lives_lost"] - column["fell"]
    picks = draws(setups, rng)
    games = len(rows) // len(checkpoints)
    out = {"games_per_checkpoint": games, "setups": len(setups), "checkpoints": {}}
    estimates(out, SEQUENCES, column, picks, checkpoints, population)

    def per_game(table, keys):
        """Counts from a table with one row per setup, checkpoint and kind, as series per game."""
        kinds = sorted({keys(r) for r in table})
        total = np.zeros((len(setups), len(checkpoints), len(kinds)))
        for r in table:
            total[setups.index(r["setup_id"]), checkpoints.index(int(r["games"])), kinds.index(keys(r))] += int(r["count"])
        return kinds, total

    def pairs(r):
        return r["first"], r["then"]

    # Two-attack strings, most common first for the last checkpoint of the bank.
    bank = read("follow-ups-bank.csv")
    last = max(int(r["games"]) for r in bank)
    common = {}
    for r in bank:
        if int(r["games"]) == last:
            common[pairs(r)] = common.get(pairs(r), 0) + int(r["count"])
    kinds, total = per_game(read(f"follow-ups-{population}.csv"), pairs)
    out["two_attack_strings_per_game"] = {"checkpoints": checkpoints}
    for pair in sorted(common, key=lambda pair: -common[pair])[:8]:
        k = kinds.index(pair) if pair in kinds else None
        part = total[..., k] if k is not None else np.zeros(total.shape[:2])
        out["two_attack_strings_per_game"][" then ".join(pair)] = series(
            part.sum(0) / games, part[picks].sum(1) / games)
    out["landed_attacks_followed_percent"] = {"checkpoints": checkpoints}
    for kind in TYPES:
        part = total[..., [k for k, (first, _) in enumerate(kinds) if first == kind]].sum(-1)
        landed = column[f"{kind}_landed"]
        out["landed_attacks_followed_percent"][kind] = series(
            100 * part.sum(0) / landed.sum(0), 100 * part[picks].sum(1) / np.maximum(landed[picks].sum(1), 1))
    kinds, total = per_game(read(f"launches-{population}.csv"), lambda r: r["attack"])
    out["launches_per_game_by_attack"] = {"checkpoints": checkpoints}
    for kind in TYPES:
        part = total[..., kinds.index(kind)] if kind in kinds else np.zeros(total.shape[:2])
        out["launches_per_game_by_attack"][kind] = series(part.sum(0) / games, part[picks].sum(1) / games)
    return out


def dodge_response(rng):
    """Dodge probability around the opponent's attacks, on recorded inputs that every checkpoint reads."""
    bands = {"0": "threats that start within 300 units", "300": "threats that start 300 to 600 units away"}
    groups = {**{label: [band] for band, label in bands.items()}, "all threats": list(bands)}

    def windows(name):
        rows = read(name)
        setups = sorted({r["setup_id"] for r in rows})
        checkpoints = [n for n in rows[0] if n.isdigit()]
        sources = sorted({r["played_by"] for r in rows}, key=int)
        picks = draws(setups, rng)
        out = {"setups": len(setups), "checkpoints": [int(c) for c in checkpoints], "percent_per_tick": {}}
        chosen = {"all games": rows, **{f"games played by {s}": [r for r in rows if r["played_by"] == s] for s in sources}}
        for label, own in chosen.items():
            block = out["percent_per_tick"][label] = {}
            for group, members in groups.items():
                total = np.zeros((len(setups), 2, 1 + len(checkpoints)))
                for r in own:
                    if r["starts_from"] in members:
                        total[setups.index(r["setup_id"]), ("before", "first_12").index(r["window"])] += [
                            int(r["moments"]), *(float(r[c]) for c in checkpoints)]
                point = 100 * total[..., 1:].sum(0) / total[..., :1].sum(0)  # [window, checkpoint]
                sample = 100 * total[picks][..., 1:].sum(1) / total[picks][..., :1].sum(1)
                block[group] = {
                    "moments": dict(before=int(total[:, 0, 0].sum()), first_12_ticks=int(total[:, 1, 0].sum())),
                    "before": series(point[0], sample[:, 0]), "first_12_ticks": series(point[1], sample[:, 1]),
                    "ratio_first_12_ticks_to_before": series(point[1] / point[0], sample[:, 1] / sample[:, 0]),
                    "ratio_last_to_imitation_first_12_ticks": dict(
                        value=round(float(point[1, -1] / point[1, 0]), 3),
                        interval=interval(sample[:, 1, -1] / sample[:, 1, 0]))}
        return out

    out = {"development": windows("dodge-windows.csv")}
    rows = read("dodge-response.csv")
    setups = sorted({r["setup_id"] for r in rows})
    checkpoints = [n for n in rows[0] if n.isdigit()]
    ticks = sorted({int(r["tick"]) for r in rows})
    picks = draws(setups, rng)
    out["development"]["ticks"] = ticks
    out["development"]["percent_by_tick"] = {}
    for band, label in bands.items():
        total = np.zeros((len(setups), len(ticks), 1 + len(checkpoints)))
        for r in rows:
            if r["starts_from"] == band:
                total[setups.index(r["setup_id"]), ticks.index(int(r["tick"]))] += [
                    int(r["moments"]), *(float(r[c]) for c in checkpoints)]
        point = 100 * total[..., 1:].sum(0) / total[..., :1].sum(0)  # [tick, checkpoint]
        sample = 100 * total[picks][..., 1:].sum(1) / total[picks][..., :1].sum(1)
        out["development"]["percent_by_tick"][label] = {
            "moments": total[..., 0].sum(0).astype(int).tolist(),
            **{c: series(point[:, i], sample[:, :, i]) for i, c in enumerate(checkpoints)}}
    if (HERE / "dodge-windows-bank.csv").exists():
        out["bank"] = windows("dodge-windows-bank.csv")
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
    # Later sections draw after the earlier ones, so adding one leaves every earlier interval as it was.
    if (HERE / "skills-bank.csv").exists():
        review["sequences"] = {population: sequences(population, rng) for population in ("development", "bank")}
    if (HERE / "dodge-windows.csv").exists():
        review["dodge_response"] = dodge_response(rng)
    if (HERE / "audit.json").exists():
        review["audit"] = json.loads((HERE / "audit.json").read_bytes())
    text = json.dumps(review, indent=1)
    text = re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda m: "[" + re.sub(r"\s+", " ", m.group(1)) + "]", text)  # lists on one line
    (HERE / "review.json").write_text(text + "\n")


if __name__ == "__main__":
    main()
