"""Meanings found for the collector's extra columns (npz "raw"), build b4352ef2 only.

Found by lining columns up with button presses, hits, landings and KOs over 99 training matches
(runs/analysis/field_events.py, field_check*.py). Names are obfuscated and change every build.
Evidence, October 25, 2026:
  airborne     B:_-Xs   1 while off the ground; agrees with vertical motion on 97% of alive ticks
  air_jumps    E:_-k4T  0 on the ground, +1 per jump press in the air (0->1, 1->2, 2->3 ...)
  stocks_left  E:_-J1z  3, 2, 1; drops at each KO
  in_move      B:_-k2m  turns on at the Light/Heavy press (median delay 0 ticks); lasts a median 37 ticks
                        for Light, 48 for Heavy
  move_id      C:_-a1H  which move: 166 distinct values after Light presses, 415 after Heavy
  dodge_at     I:_-E2P  game time of the last Dodge press (always press time - 16 ms)
  dodge_wait   E:_-U5V  nonzero for about 1.6 s after a dodge (the cooldown)
  stun_state   E:_-K1y  goes 1 -> 2 when hit and back after a median ~30 ticks
  stun_amount  E:_-a4A  jumps when hit (median 58) and decays to 0 within ~20 ticks
  hit_taken_at E:_-w3S  game time of the last hit taken (updates on 100% of hits)
C:_-d6H counts weapon pickups/throws rather than holding a weapon.

EXTRA_COLUMNS (October 25, 2026) come from the decompiled code (data/game-mod/NOTES.md, "Facing and held weapon")
and are logged only by recorder builds from that date on (arena 48039431..., collector 6457015a...); older
matches don't have them, and they are not inputs v3:
  facing_left B:_-g4W  verified: LeftFacing (set by _-w4M, as set_LeftFacing in the 7.04 deobfuscation); while
                       grounded it is 1 on 95% of ticks holding Left only and 3.5% holding Right only
  left        B:_-R1Q  verified: Left (set by _-m1Y together with LeftFacing); equals facing_left on 98% of ticks
  held_kind   X:held_kind  verified on pickups and KOs: 0 nothing, 1 weapon, 2 other item (gadget), from
                       Entity._-M1d._-Y3P._-166._-G17; turned 0 -> 1 after 7 of 10 Throw presses while unarmed, and
                       back to 0 at KOs; throwing a weapon away not observed yet
  held_slot   X:held_slot  0 nothing, 1 or 2 = the legend's mBaseWeapon1 or 2 (by the item's weapon name _-A6s),
                       3 other; both 1 and 2 seen in 2 matches
"""
from __future__ import annotations

import numpy as np

COLUMNS = {
    "airborne": "B:_-Xs", "air_jumps": "E:_-k4T", "stocks_left": "E:_-J1z", "in_move": "B:_-k2m",
    "move_id": "C:_-a1H", "dodge_at": "I:_-E2P", "dodge_wait": "E:_-U5V", "stun_state": "E:_-K1y",
    "stun_amount": "E:_-a4A", "hit_taken_at": "E:_-w3S",
}


EXTRA_COLUMNS = {"facing_left": "B:_-g4W", "left": "B:_-R1Q", "held_kind": "X:held_kind", "held_slot": "X:held_slot"}

# V3_COLUMNS (October 26, 2026; collector-3 builds; data/game-mod/NOTES.md, "Items, powers, platforms (v3)"):
#   wall           E:_-jS     wall-cling direction 0 / 1 / 2 (mWallDirection; IsDodgeLocked tests it); 1,676 + 1,747
#                             wall ticks of 0.9 M in 30 matches
#   recovery_used  C:_-T5y    set by powers with an ExhaustedVersion (recovery), cleared by the air-options reset on
#                             landing or a wall; on after 96% of air up-heavies, 9% of air down-heavies
#   dodging        B:_-g1F    the dodging flag (protected boolean, Entity._-R35)
#   dodge_invuln_ms, respawn_invuln_ms, power_id, power_frame: derived X columns written by the v3 recorder
V3_COLUMNS = {"wall": "E:_-jS", "recovery_used": "C:_-T5y", "dodging": "B:_-g1F", "dodge_invuln_ms": "X:dodge_invuln_ms",
              "respawn_invuln_ms": "X:respawn_invuln_ms", "power_id": "X:power_id", "power_frame": "X:power_frame"}


def extract(z):
    """Named per-tick arrays [T, P] from an opened collector npz (needs "raw" and "raw_fields")."""
    index = {str(n): i for i, n in enumerate(z["raw_fields"])}
    raw = np.nan_to_num(z["raw"].astype(np.float64))
    out = {name: raw[:, :, index[col]] for name, col in {**COLUMNS, **EXTRA_COLUMNS, **V3_COLUMNS}.items() if col in index}
    if "dodge_at" in out:
        dodge = np.zeros(out["dodge_at"].shape, bool)
        dodge[1:] = out["dodge_at"][1:] != out["dodge_at"][:-1]
        out["dodge_start"] = dodge
    if "in_move" in out:
        start = np.zeros(out["in_move"].shape, bool)
        start[1:] = (out["in_move"][1:] != 0) & (out["in_move"][:-1] == 0)
        out["move_start"] = start
    if "stun_state" in out:
        out["stunned"] = out["stun_state"] == 2
    return out
