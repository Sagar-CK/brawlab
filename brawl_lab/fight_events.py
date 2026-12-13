"""Event definitions shared by the replay archive and sequence study."""

import re

import numpy as np

TYPES = {
    "Neutral": "neutral_light",
    "Side": "side_light",
    "Down": "down_light",
    "Air": "neutral_air",
    "AirSide": "side_air",
    "AirDown": "down_air",
    "AirUpHeavy": "recovery",
    "GroundPound": "ground_pound",
    "Smash": "signature",
}
NAMED = re.compile(
    r"[A-Z][a-z]+(Neutral|Side|Down|AirSide|AirDown|AirUpHeavy|Air|GroundPound|Smash)(\w*)"
)
WEAPONS = (1, 102, 103, 106, 107, 115, 116, 118, 120, 123, 127, 130, 133, 143, 146, 165)
REACH = 100
ATTACK = (1 << 6) | (1 << 7)  # Heavy and Light


def attack_type(name):
    """The game names a move by weapon and attack, as in SwordAirSide or BowSmashNeutralSamurai."""
    match = NAMED.fullmatch(name or "")
    if not match or (match.group(2) and match.group(1) != "Smash"):
        return "other"
    return TYPES[match.group(1)]


def attack_starts(game, who=0):
    moving = game.in_move[:, who] != 0
    start = np.flatnonzero((~moving[:-1] & moving[1:]) & game.alive[1:].all(axis=1)) + 1
    pressed = (game.mask[:, who] & ATTACK) != 0
    # Difference of prefix sums tests the inclusive seven-tick input window.
    presses = np.r_[0, np.cumsum(pressed)]
    return start[presses[start + 1] > presses[np.maximum(start - 6, 0)]]


def weapon_visits(game):
    """Visits and confirmed pickups, matching the picked item to one that was within reach."""
    alive, held = game.alive[:, 0], game.held_kind[:, 0]
    ids, state = game.item("item_id"), game.item("state")
    weapon = (game.item("present") > 0) & np.isin(ids, WEAPONS)
    close = (
        weapon
        & np.isin(state, (0, 2))
        & (
            (game.item("x") - game.x[:, :1]) ** 2
            + (game.item("y") - game.y[:, :1]) ** 2
            <= REACH**2
        )
    )
    eligible = alive & (held == 0) & close.any(1)
    ends = np.flatnonzero(eligible[:-1] & ~eligible[1:])
    acquired = (held[:-1] == 0) & (held[1:] == 1) & alive[:-1] & alive[1:]
    other = (game.held_kind[:-1, 1] == 0) & (game.held_kind[1:, 1] == 1)
    uid, created = game.item("uid"), game.item("created")
    pickups = 0
    for t in ends[acquired[ends]]:
        picked = weapon[t + 1] & (state[t + 1] == 7)
        before = set(zip(ids[t, close[t]], uid[t, close[t]], created[t, close[t]]))
        after = set(zip(ids[t + 1, picked], uid[t + 1, picked], created[t + 1, picked]))
        matching = before & after
        pickups += len(matching) == 1 and not other[t]
    return len(ends), pickups
