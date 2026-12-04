"""Count the sequences that decide a fight in each archived game: strings of attacks, attacks on
an opponent off the stage, launches, dodges that are answered, and returns to the stage.

All measures describe games the policy actually played, and reuse the attack and the trip off
the stage defined in behavior.py. A fighter is off the stage while it is on such a trip.

attack type   the move the game names at the attack's first tick: neutral, side or down light on
              the ground, the same three in the air, recovery (heavy in the air), ground pound
              (down heavy in the air) and signature (heavy on the ground)
follow-up     a landed attack whose first hit comes within 40 ticks of the last hit of the landed
              attack before it, with no hit taken and no life lost by either fighter in between
string        a landed attack with the follow-ups that chain onto it
off-stage hit a landed attack whose first hit comes with the opponent off the stage
launch        the opponent loses a life within 80 ticks of the last hit of a landed attack; on the
              development games one launched life in ten ends below the stage, and four in five of
              the lives lost later than that
threat        an attack the opponent starts within 600 units of the policy's fighter while that
              fighter is free: alive, not held, and not in a move, a dodge or a hit reaction
dodged        the fighter is invulnerable from a dodge on at least one tick of the threat
answered      a threat that is dodged and misses, after which the fighter lands an attack whose
              first hit comes within 60 ticks of the threat's last tick
by chance     the same count for windows of each answer window's length placed on every tick of
              the game with both fighters alive, which is what the fighter's hit rate alone gives
knocked off   a trip off the stage with a hit taken during it or in the 30 ticks before it
below         the trip goes lower than the lowest fixed floor
fell          the trip is lost and its last tick is lower than the lowest fixed floor; a trip lost
              anywhere else ends at the side or the top of the screen
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import Counter

import numpy as np
import torch

import behavior
from behavior import changed
from common import CHECKPOINTS, FIGURES, RUNS, Game, load_index

TYPES = dict(Neutral="neutral_light", Side="side_light", Down="down_light", Air="neutral_air", AirSide="side_air",
             AirDown="down_air", AirUpHeavy="recovery", GroundPound="ground_pound", Smash="signature")
NAMED = re.compile(r"[A-Z][a-z]+(Neutral|Side|Down|AirSide|AirDown|AirUpHeavy|Air|GroundPound|Smash)(\w*)")
FOLLOW, WINDOWS = 40, (30, 40, 60)  # ticks from one landed attack's last hit to the next one's first
REACH, ANSWER, KNOCK, LAUNCH = 600, 60, 30, 80
COUNTS = (*(name for kind in (*TYPES.values(), "other") for name in (kind, f"{kind}_landed")), "damage",
          *(f"follow_ups_{window}" for window in WINDOWS), "strings_of_3", "off_stage_hits", "launches",
          "launches_follow_up", "launches_off_stage", "opponent_knocked_trips", "opponent_knocked_trips_lost",
          "opponent_attacks", "opponent_landed",
          "threats", "threats_hit", "threats_dodged", "threats_dodged_hit", "threats_answered",
          "threats_answered_by_chance", "threats_missed_undodged_answered", "threats_missed_undodged_by_chance",
          "dodges",
          "knocked_trips", "knocked_trips_lost", "knocked_trips_fell", "own_trips", "own_trips_lost",
          "own_trips_fell", "trips_below", "trips_below_lost")


def attack_type(name):
    """The game names a move by weapon and attack, as in SwordAirSide or BowSmashNeutralSamurai."""
    match = NAMED.fullmatch(name or "")
    if not match or (match.group(2) and match.group(1) != "Smash"):
        return "other"
    return TYPES[match.group(1)]


def spans(flag):
    """First tick and the tick after the last of each run of True."""
    edges = np.diff(np.concatenate([[0], flag.astype(np.int8), [0]]))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def attacks(game, who):
    """Each attack by fighter `who`: first and last tick, type, the ticks its hits register and their damage."""
    other = 1 - who
    names = {int(number): name for number, name in game.report["power_names"].items()}
    hit = changed(game.hit_taken_at[:, other])
    gain = np.clip(np.diff(game.damage[:, other], prepend=game.damage[:1, other]), 0, None)
    out = []
    for start, end in behavior.moves(game, who):
        ticks = start + np.flatnonzero(hit[start:end + 2])
        out.append(dict(start=int(start), end=int(end), type=attack_type(names.get(int(game.move_id[start, who]))),
                        hits=ticks, damage=float(gain[ticks].sum())))
    return out


def strings(landed, breaks, window=FOLLOW):
    """Landed attacks grouped into strings; `breaks` are ticks that end a string."""
    out = []
    for attack in landed:
        last = out[-1][-1]["hits"][-1] if out else None
        if out and attack["hits"][0] - last <= window and not ((breaks > last) & (breaks < attack["hits"][0])).any():
            out[-1].append(attack)
        else:
            out.append([attack])
    return out


def breaks(game):
    """Ticks where the policy's fighter takes a hit or either fighter loses a life."""
    lost = game.in_play[:-1] & ~game.in_play[1:]
    return np.flatnonzero(changed(game.hit_taken_at[:, 0]) | np.concatenate([[False], lost.any(1)]))


def free(game):
    """True where the policy's fighter is alive, not held, and not in a move, a dodge or a hit reaction."""
    return game.alive[:, 0] & (game.in_move[:, 0] == 0) & (game.dodging[:, 0] == 0) & (game.stun_state[:, 0] == 0)


def threats(game, theirs, mine):
    """Opponent attacks that start near the free policy fighter, each with hit, dodged, answered, distance.

    `chance` is the share of ticks with both fighters alive from which a window as long as this
    threat's answer window would also hold the first hit of a landed attack.
    """
    able = free(game)
    distance = np.hypot(game.x[:, 0] - game.x[:, 1], game.y[:, 0] - game.y[:, 1])
    invulnerable = game.dodge_invuln_ms[:, 0] > 0
    first_hits = np.array([attack["hits"][0] for attack in mine if len(attack["hits"])], int)
    both = np.flatnonzero(game.alive.all(1))
    wait = np.full(game.ticks, game.ticks)  # ticks until the next landed attack's first hit, from each tick
    if len(first_hits):
        later = np.searchsorted(first_hits, both, "right")
        wait[both[later < len(first_hits)]] = first_hits[later[later < len(first_hits)]] - both[later < len(first_hits)]
    out = []
    for attack in theirs:
        start, end = attack["start"], attack["end"]
        if able[start] and distance[start] <= REACH:
            hit, dodged = len(attack["hits"]) > 0, bool(invulnerable[start:end + 1].any())
            lands = bool(((first_hits > start) & (first_hits <= end + ANSWER)).any())
            out.append(dict(attack=attack, hit=hit, dodged=dodged, answered=dodged and not hit and lands,
                            plain_answered=not dodged and not hit and lands, distance=float(distance[start]),
                            chance=float((wait[both] <= end + ANSWER - start).mean())))
    return out


def off_stage(game, geometry, who=0):
    """True where fighter `who` is in play and in the air with no fixed floor anywhere below."""
    return game.in_play[:, who] & (game.airborne[:, who] != 0) & ~behavior.over_floor(game, geometry, who)


def trips(game, geometry, who=0):
    """Each finished trip off the stage: first tick, tick after the last, lost, knocked off, below, fell."""
    playing, off = game.in_play[:, who], off_stage(game, geometry, who)
    hit = changed(game.hit_taken_at[:, who])
    under = game.y[:, who] > max(height for height, _, _ in behavior.fixed_floors(game, geometry))
    return [dict(start=int(start), stop=int(stop), lost=bool(not playing[stop]),
                 knocked=bool(hit[max(0, start - KNOCK):stop].any()), below=bool(under[start:stop].any()),
                 fell=bool(not playing[stop] and under[stop - 1]))
            for start, stop in spans(off) if stop < game.ticks]


def measure(game, geometry):
    mine, theirs = attacks(game, 0), attacks(game, 1)
    landed = [attack for attack in mine if len(attack["hits"])]
    counts = Counter()
    for attack in mine:
        counts[attack["type"]] += 1
        counts[f"{attack['type']}_landed"] += len(attack["hits"]) > 0
    counts["damage"] = round(sum(attack["damage"] for attack in mine), 2)
    counts["threats_answered_by_chance"] = counts["threats_missed_undodged_by_chance"] = 0.0
    stops = breaks(game)
    for window in WINDOWS:
        counts[f"follow_ups_{window}"] = len(landed) - len(strings(landed, stops, window))
    chained = strings(landed, stops)
    counts["strings_of_3"] = sum(len(string) >= 3 for string in chained)
    follow_ups = {id(attack) for string in chained for attack in string[1:]}
    out = off_stage(game, geometry, 1)
    outside = {id(attack) for attack in landed if out[attack["hits"][0] - 1]}
    counts["off_stage_hits"] = len(outside)
    finishers = Counter()
    for tick in np.flatnonzero(game.in_play[:-1, 1] & ~game.in_play[1:, 1]):  # the last tick of an opponent life
        before = [attack for attack in landed if attack["hits"][-1] <= tick]
        last = max(before, key=lambda attack: attack["hits"][-1]) if before else None
        if last and tick - last["hits"][-1] <= LAUNCH:
            counts["launches"] += 1
            counts["launches_follow_up"] += id(last) in follow_ups
            counts["launches_off_stage"] += id(last) in outside
            finishers[last["type"]] += 1
    for trip in trips(game, geometry, 1):
        counts["opponent_knocked_trips"] += trip["knocked"]
        counts["opponent_knocked_trips_lost"] += trip["knocked"] and trip["lost"]
    counts["opponent_attacks"], counts["opponent_landed"] = len(theirs), sum(len(a["hits"]) > 0 for a in theirs)
    for threat in threats(game, theirs, mine):
        counts["threats"] += 1
        counts["threats_hit"] += threat["hit"]
        counts["threats_dodged"] += threat["dodged"]
        counts["threats_dodged_hit"] += threat["hit"] and threat["dodged"]
        counts["threats_answered"] += threat["answered"]
        counts["threats_answered_by_chance"] += threat["chance"] * (threat["dodged"] and not threat["hit"])
        counts["threats_missed_undodged_answered"] += threat["plain_answered"]
        counts["threats_missed_undodged_by_chance"] += threat["chance"] * (not threat["dodged"] and not threat["hit"])
    counts["dodges"] = sum(1 for _ in spans((game.dodge_invuln_ms[:, 0] > 0) & game.in_play[:, 0]))
    for trip in trips(game, geometry):
        kind = "knocked_trips" if trip["knocked"] else "own_trips"
        counts[kind] += 1
        counts[f"{kind}_lost"] += trip["lost"]
        counts[f"{kind}_fell"] += trip["fell"]
        counts["trips_below"] += trip["below"]
        counts["trips_below_lost"] += trip["below"] and trip["lost"]
    pairs = Counter((a["type"], b["type"]) for string in chained for a, b in zip(string, string[1:]))
    return counts, pairs, finishers


def write(name, rows):
    with (FIGURES / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("populations", nargs="+", choices=("development", "bank"))
    args = parser.parse_args()
    stages = torch.load(RUNS / CHECKPOINTS[0][0], map_location="cpu", weights_only=True)["assets"]["stages"]
    for population in args.populations:
        rows, chains, ends = [], Counter(), Counter()
        for entry in load_index(population):
            game = Game(entry)
            counts, pairs, finishers = measure(game, stages[game.stage])
            rows.append(dict(games=entry["games"], setup_id=entry["setup_id"], policy_slot=entry["policy_slot"],
                             level=entry["level"],
                             **{name: round(counts[name], 3) if isinstance(counts[name], float) else counts[name]
                                for name in COUNTS},
                             lives_lost=entry["stocks_lost"], lives_taken=entry["stocks_taken"],
                             self_destructs=entry["self_destructs"]))
            for (first, then), count in pairs.items():
                chains[entry["games"], entry["setup_id"], first, then] += count
            for kind, count in finishers.items():
                ends[entry["games"], entry["setup_id"], kind] += count
        rows.sort(key=lambda row: (row["games"], row["setup_id"], row["policy_slot"]))
        write(f"skills-{population}.csv", rows)
        write(f"follow-ups-{population}.csv", [dict(games=games, setup_id=setup, first=first, then=then, count=count)
                                               for (games, setup, first, then), count in sorted(chains.items())])
        write(f"launches-{population}.csv", [dict(games=games, setup_id=setup, attack=kind, count=count)
                                             for (games, setup, kind), count in sorted(ends.items())])
        print(population, len(rows), "games")


if __name__ == "__main__":
    main()
