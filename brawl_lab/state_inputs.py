"""Policy inputs, version 3: closer to the game's own internal state, and nothing that only exists in CPU games.

Changes from version 2 (brawl_lab.state_policy.features):
  * the opponent's bot level is gone (an unseen human opponent has none); our own level stays, as a style tag
    that is set to Chosen at play time;
  * per fighter: airborne, air jumps used, in a move, dodge cooling down, knocked-back state and amount
    (brawl_lab.state_fields);
  * ids for learned embeddings: our legend, the opponent's legend, the stage, our current move, theirs.
Version 4 adds, per fighter: facing left, the held item (none / the legend's weapon 1 / weapon 2 / other) and a
"known" flag, which is 0 for matches recorded before these columns were logged (October 25, 2026).
Shared by the packer, the trainer and the live policy server, so all three build exactly the same inputs.
"""
from __future__ import annotations

import numpy as np

LIFE_STATES, INPUT_BITS, DIFFICULTIES = 8, 10, 11
MOVE_IDS = 5000  # move ids seen go up to 4,200
ID_COLUMNS = ("own_legend", "opponent_legend", "stage", "own_move", "opponent_move")
FIGHTER_DIMS = {"v3": 32, "v4": 38}  # features per fighter; our own level (11) follows our fighter's block


def level_slice(version):
    """Where our own bot level sits in a view, for metrics by level."""
    n = FIGHTER_DIMS[version]
    return slice(n, n + DIFFICULTIES)


def norm(name):
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def id_sizes(vocab):
    """Embedding table sizes, index 0 meaning unknown."""
    return [len(vocab["legends"]) + 1, len(vocab["legends"]) + 1, len(vocab["stages"]) + 1, MOVE_IDS, MOVE_IDS]


def per_fighter(fields, state, status, version="v3"):
    """Features every fighter has, [T, P, FIGHTER_DIMS[version]], plus held masks [T, P] and move ids [T, P]."""
    col = {name: i for i, name in enumerate(fields)}
    s = np.nan_to_num(state, nan=0.0).astype(np.float32)
    t, p = s.shape[:2]
    mask = s[..., col["input_mask"]].astype(np.int64) & ((1 << INPUT_BITS) - 1)
    life = np.clip(s[..., col["life_state"]].astype(np.int64), 0, LIFE_STATES - 1)

    def get(name):
        v = status.get(name)
        return np.zeros((t, p), np.float32) if v is None else np.nan_to_num(np.asarray(v, np.float32))

    knocked = np.clip(get("stun_state").astype(np.int64), 0, 2)
    parts = [
        s[..., [col["x"], col["y"]]] / 1000.0,
        s[..., [col["vx"], col["vy"]]] / 100.0,
        s[..., [col["damage"]]] / 100.0,
        s[..., [col["stocks"]]] / 3.0,
        np.eye(LIFE_STATES, dtype=np.float32)[life],
        ((mask[..., None] >> np.arange(INPUT_BITS)) & 1).astype(np.float32),
        (get("airborne") != 0)[..., None].astype(np.float32),
        np.clip(get("air_jumps"), 0, 6)[..., None] / 3.0,
        (get("in_move") != 0)[..., None].astype(np.float32),
        (get("dodge_wait") != 0)[..., None].astype(np.float32),
        np.eye(3, dtype=np.float32)[knocked],
        get("stun_amount")[..., None] / 100.0,
    ]
    if version == "v4":
        known = float("held_slot" in status and "facing_left" in status)
        slot = np.clip(get("held_slot").astype(np.int64), 0, 3)
        parts += [(get("facing_left") != 0)[..., None].astype(np.float32),
                  np.eye(4, dtype=np.float32)[slot] * known,
                  np.full((t, p, 1), known, np.float32)]
    moves = np.clip(get("move_id").astype(np.int64), 0, MOVE_IDS - 1)
    return np.concatenate(parts, axis=-1), mask, moves


def views(fields, state, status, legends, stage, levels, vocab, version="v3"):
    """One sequence per fighter: (floats [T, 79], ids [T, 5], held masks [T]).

    legends: legend name per fighter; stage: stage name; levels: bot level id per fighter (only each fighter's own
    level is used); vocab: {"legends": [...], "stages": [...]} from the packed data or the checkpoint."""
    feat, mask, moves = per_fighter(fields, state, status, version)
    t, p = feat.shape[:2]
    legend_index = {norm(n): i + 1 for i, n in enumerate(vocab["legends"])}
    stage_index = {norm(n): i + 1 for i, n in enumerate(vocab["stages"])}
    leg = [legend_index.get(norm(n), 0) for n in legends]
    stg = stage_index.get(norm(stage), 0)
    out = []
    for a in range(p):
        b = 1 - a if p == 2 else (a + 1) % p
        level = np.zeros((t, DIFFICULTIES), np.float32)
        level[:, int(np.clip(levels[a] if levels else 0, 0, DIFFICULTIES - 1))] = 1
        x = np.concatenate([feat[:, a], level, feat[:, b], feat[:, a, :4] - feat[:, b, :4]], axis=-1)
        ids = np.stack([np.full(t, leg[a]), np.full(t, leg[b]), np.full(t, stg), moves[:, a], moves[:, b]], axis=-1)
        out.append((x.astype(np.float32), ids.astype(np.int16), mask[:, a]))
    return out


def from_npz(z, vocab, version="v3"):
    """views() for one converted collector match (an open npz with state, raw and report)."""
    import json

    from .state_fields import extract
    fields = [str(f) for f in z["fields"]]
    meta = json.loads(str(z["report"]))
    order = sorted(meta["entities"], key=int)
    levels = [int(meta.get("difficulty", {}).get(k) or 0) for k in order]
    return views(fields, z["state"], extract(z), [meta["entities"][k] for k in order], meta.get("stage"), levels, vocab,
                 version)
