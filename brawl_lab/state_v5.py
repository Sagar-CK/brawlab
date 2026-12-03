"""Policy v5: the v3 recorder's full state in, every button combination out, cacheable attention.

Changes from the v4 policy (brawl_lab.state_policy, brawl_lab.state_inputs):
  * Inputs: the world block of collector-3 matches (brawl_lab.collector_dataset format 3): items on the stage, active
    powers (projectiles, lingering hitboxes) per fighter, moving platforms, the weapon/gadget spawner and the match
    clock; plus dodge and respawn invincibility, the current power, recovery used and wall cling per fighter. No
    relative block: both fighters' absolute state is in every token. Items and powers are sets (a slot's position in
    the game's list means nothing), so each slot is encoded by a shared small network, with its offset from both
    fighters, and summed.
  * Output: all 1,024 held-button masks (10 bits), so no combination is out of reach, and K heads for the masks at
    t+1 .. t+K (an action chunk). Head 1 is the policy; the others are extra training signal and allow committing
    to a few ticks at once.
  * Attention: rotary position embeddings and a sliding window (each layer sees the last `window` ticks, 128 = 2 s),
    so a live game can keep a per-layer key/value cache and run one token per tick (Policy.step); the receptive
    field is layers x window.

Data: a match is stored once as a compact record (both fighters, uint8 codes and float16 values; record_from_npz);
the "own" fighter is chosen at batch time by swapping the fighter axis (swap_view), so both fighters of every match
are training sequences. The live server builds the same record one tick at a time (record_from_request), from the
request-v4 fields, which equal the logged ones.

All world times are used as differences from the current tick (age, time left, time until next spawn), so match-
relative times (converted matches) and absolute game times (live requests) give the same inputs.
"""
from __future__ import annotations

import io
import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

INPUT_BITS, MASKS, MOVE_IDS = 10, 1024, 5000
K_ITEMS, K_POW, K_PLAT = 6, 4, 6  # most seen at once: 4 items, 4 powers per fighter, 5 moving platforms
FIELDS = ["x", "y", "vx", "vy", "damage", "life_state", "input_mask", "replay_input_mask", "stocks"]
ITEM_FIELDS = ["present", "item_id", "state", "x", "y", "vx", "vy", "thrower", "team", "uid", "created", "duration",
               "stuck_to", "triggered", "armed", "armed_at", "exploded_at", "picked_at", "landed"]
POWER_FIELDS = ["present", "power_id", "method", "x", "y", "origin_x", "origin_y", "frame", "facing_left"]
PLATFORM_FIELDS = ["present", "plat_id", "x", "y", "moving"]
SPAWNER_FIELDS = ["weapon_last", "weapon_jitter", "weapon_max", "weapon_count", "weapon_next", "gadget_last",
                  "gadget_jitter", "gadget_max", "gadget_count", "gadget_next", "spawn_cycle", "clock_left_ms"]

FIGHTER_FLOATS = ["present", "x", "y", "vx", "vy", "damage", "stocks", "air_jumps", "stun_amount", "dodge_wait",
                  "dodge_invuln", "respawn_invuln", "power_frame"]
FIGHTER_CODES = {"life_state": 8, "airborne": 2, "in_move": 2, "dodging": 2, "facing_left": 2, "recovery_used": 2,
                 "wall": 3, "stun_state": 3, "held_kind": 3, "held_slot": 4}
ITEM_FLOATS = ["x", "y", "vx", "vy", "age", "left", "since_armed"]
ITEM_CODES = {"present": 2, "item_id": 256, "state": 8, "thrower": 4, "stuck_to": 4, "triggered": 2, "armed": 2,
              "landed": 2}
POWER_FLOATS = ["x", "y", "origin_x", "origin_y", "frame"]
POWER_CODES = {"present": 2, "method": 16, "facing_left": 2}
PLAT_FLOATS = ["x", "y"]
PLAT_CODES = {"present": 2, "plat_id": 32, "moving": 2}
WORLD_FLOATS = ["weapon_next", "weapon_count", "weapon_max", "gadget_next", "gadget_count", "gadget_max", "clock_left"]
WORLD_CODES = {"weapon_next": 5, "gadget_next": 5}  # 0 a time, 1 unset (0), 2 no rule (-1), 3 at the cap (-2), 4 no cap (-3)
SWAP = np.array([0, 2, 1, 3], np.uint8)  # thrower / stuck_to codes (0 none, 1 fighter 0, 2 fighter 1, 3 other) per view


def norm(name):
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def make_vocab(manifest):
    """Legend and stage names, sorted, from a state_manifest file's matches (index 0 = unknown)."""
    legends = sorted({norm(n) for m in manifest["matches"] for n in m["entities"].values()})
    stages = sorted({norm(m["stage"]) for m in manifest["matches"]})
    return {"legends": legends, "stages": stages}


def _times(v, now):
    """Seconds from now for recorder times; sentinels (0 unset, -1, -2, -3) become 0 with their code."""
    v = np.asarray(v, np.float64)
    real = ~np.isin(v, (0.0, -1.0, -2.0, -3.0)) & np.isfinite(v)
    code = np.select([real, v == 0, v == -1, v == -2], [0, 1, 2, 3], 4).astype(np.uint8)
    return np.where(real, (v - now) / 1000.0, 0.0), code, real


def build(t, state, status, items, powers, platforms, spawner, entity_ids, *, slots=None):
    """Compact record arrays for T ticks of one match (both fighters, entity order).

    t [T] ms (match-relative or absolute, the same clock as the world times); state [T, 2, 9] in FIELDS order;
    status: name -> [T, 2] from brawl_lab.state_fields names; items [T, 8, 19], powers [T, 2, 4, 9],
    platforms [T, 10, 5], spawner [T, 12] in the recorder's field order with a leading present channel
    (spawner has none); entity_ids: the fighters' entity ids in entity order (thrower and stuck_to use them)."""
    n_items, n_pow, n_plat = slots or (K_ITEMS, K_POW, K_PLAT)
    T = len(t)
    now = np.asarray(t, np.float64)[:, None]
    present = np.isfinite(state[..., 0])
    s = np.nan_to_num(np.asarray(state, np.float64))

    def get(name):
        v = status.get(name)
        return np.zeros((T, 2)) if v is None else np.nan_to_num(np.asarray(v, np.float64))

    ff = np.stack([present, s[..., 0] / 1000, s[..., 1] / 1000, np.clip(s[..., 2] / 100, -30, 30),
                   np.clip(s[..., 3] / 100, -30, 30), np.clip(s[..., 4] / 100, 0, 10), s[..., 8] / 3,
                   np.clip(get("air_jumps"), 0, 8) / 3, np.clip(get("stun_amount") / 100, 0, 10),
                   np.clip(get("dodge_wait"), 0, 8) / 7, np.clip(get("dodge_invuln_ms"), 0, 1000) / 320,
                   np.clip(get("respawn_invuln_ms"), 0, 5000) / 2500, np.clip(get("power_frame"), 0, 300) / 60], -1)
    fc = np.stack([np.clip(s[..., 5], 0, 7), get("airborne") != 0, get("in_move") != 0, get("dodging") != 0,
                   get("facing_left") != 0, get("recovery_used") != 0, np.clip(get("wall"), 0, 2),
                   np.clip(get("stun_state"), 0, 2), np.clip(get("held_kind"), 0, 2), np.clip(get("held_slot"), 0, 3)], -1)
    mask = s[..., 6].astype(np.int64) & (MASKS - 1)
    move = np.clip(get("move_id"), 0, MOVE_IDS - 1)
    power = np.clip(get("power_id") + 1, 0, MOVE_IDS - 1)  # 0 = no power

    def who(ids):  # entity id -> 0 none, 1 / 2 the fighters, 3 other
        ids = np.nan_to_num(np.asarray(ids, np.float64)).astype(np.int64)
        out = np.where(ids == 0, 0, 3)
        for j, e in enumerate(entity_ids[:2]):
            out = np.where(ids == e, j + 1, out)
        return out

    it = np.nan_to_num(np.asarray(items, np.float64))[:, :n_items]
    f = {n: it[..., k] for k, n in enumerate(ITEM_FIELDS)}
    age, _, has_age = _times(f["created"], now)
    since_armed, _, armed_real = _times(f["armed_at"], now)
    left = np.where(has_age & (f["duration"] > 0), f["duration"] / 1000 + age, 0)  # age is negative: created - now
    itf = np.stack([f["x"] / 1000, f["y"] / 1000, np.clip(f["vx"] / 100, -30, 30), np.clip(f["vy"] / 100, -30, 30),
                    np.clip(-age, 0, 60) / 10, np.clip(left, 0, 60) / 10, np.clip(-since_armed, 0, 60) / 10 * armed_real], -1)
    itc = np.stack([f["present"] > 0, np.clip(f["item_id"], 0, 255), np.clip(f["state"], 0, 7), who(f["thrower"]),
                    who(f["stuck_to"]), f["triggered"] != 0, f["armed"] != 0, f["landed"] != 0], -1)
    itf *= itc[..., :1]

    pw = np.nan_to_num(np.asarray(powers, np.float64))[:, :2, :n_pow]
    g = {n: pw[..., k] for k, n in enumerate(POWER_FIELDS)}
    pwf = np.stack([g["x"] / 1000, g["y"] / 1000, g["origin_x"] / 1000, g["origin_y"] / 1000,
                    np.clip(g["frame"], 0, 300) / 60], -1) * (g["present"] > 0)[..., None]
    pwc = np.stack([g["present"] > 0, np.clip(g["method"], 0, 15), g["facing_left"] != 0], -1)
    pwid = np.where(g["present"] > 0, np.clip(g["power_id"] + 1, 0, MOVE_IDS - 1), 0)

    pl = np.nan_to_num(np.asarray(platforms, np.float64))[:, :n_plat]
    plf = pl[..., 2:4] / 1000 * (pl[..., :1] > 0)
    plc = np.stack([pl[..., 0] > 0, np.clip(pl[..., 1], 0, 31), pl[..., 4] != 0], -1)

    sp = np.asarray(spawner, np.float64)
    h = {n: sp[:, k] for k, n in enumerate(SPAWNER_FIELDS)}
    wnext, wcode, _ = _times(h["weapon_next"], now[:, 0])
    gnext, gcode, _ = _times(h["gadget_next"], now[:, 0])
    wf = np.stack([np.clip(wnext, -5, 60) / 10, np.clip(h["weapon_count"], 0, 8) / 4, np.clip(h["weapon_max"], 0, 8) / 4,
                   np.clip(gnext, -5, 60) / 10, np.clip(h["gadget_count"], 0, 8) / 4, np.clip(h["gadget_max"], 0, 8) / 4,
                   np.clip(np.nan_to_num(h["clock_left_ms"]) / 480000, -2, 2)], -1)
    wc = np.stack([wcode, gcode], -1)
    return {"ff": ff.astype(np.float16), "fc": fc.astype(np.uint8), "mask": mask.astype(np.int16),
            "move": move.astype(np.int16), "power": power.astype(np.int16),
            "itf": itf.astype(np.float16), "itc": itc.astype(np.uint8),
            "pwf": pwf.astype(np.float16), "pwc": pwc.astype(np.uint8), "pwid": pwid.astype(np.int16),
            "plf": plf.astype(np.float16), "plc": plc.astype(np.uint8),
            "wf": wf.astype(np.float16), "wc": wc.astype(np.uint8)}


PER_TICK = ("ff", "fc", "mask", "move", "power", "itf", "itc", "pwf", "pwc", "pwid", "plf", "plc", "wf", "wc")
FIGHTER_AXIS = {"ff": 1, "fc": 1, "mask": 1, "move": 1, "power": 1, "pwf": 1, "pwc": 1, "pwid": 1}  # axis after T


def record_from_npz(data, vocab):
    """Record for one converted collector-3 match (npz bytes, a path or an open NpzFile)."""
    from .state_fields import extract
    z = np.load(io.BytesIO(data), allow_pickle=False) if isinstance(data, (bytes, bytearray)) else data
    if not hasattr(z, "files"):
        z = np.load(z, allow_pickle=False)
    if [str(x) for x in z["fields"]] != FIELDS or [str(x) for x in z["item_fields"]] != ITEM_FIELDS or \
            [str(x) for x in z["power_fields"]] != POWER_FIELDS or [str(x) for x in z["platform_fields"]] != PLATFORM_FIELDS \
            or [str(x) for x in z["spawner_fields"]] != SPAWNER_FIELDS:
        raise ValueError("not a collector-3 (format 3) match")
    report = json.loads(str(z["report"]))
    order = sorted(report["entities"], key=int)
    rec = build(z["t_ms"], z["state"], extract(z), z["items"], z["powers"], z["platforms"], z["spawner"],
                [int(k) for k in order])
    legends = {n: i + 1 for i, n in enumerate(vocab["legends"])}
    stages = {n: i + 1 for i, n in enumerate(vocab["stages"])}
    rec["legends"] = np.array([legends.get(norm(report["entities"][k]), 0) for k in order], np.int16)
    rec["stage"] = np.int16(stages.get(norm(report.get("stage")), 0))
    rec["levels"] = np.array([int((report.get("difficulty") or {}).get(k) or 0) for k in order], np.int16)
    if "expert" in z.files:  # DAgger matches (brawl_lab.state_dagger): the teacher's mask per fighter, -1 = no label
        rec["expert"] = z["expert"].astype(np.int16)
    if "outcome" in z.files:  # brawl_lab.state_outcome: 1 good, 2 bad attack press per fighter, else 0
        rec["outcome"] = z["outcome"].astype(np.int8)
    return rec


def swap_view(chunk):
    """The same ticks seen from fighter 1: fighter axes reversed, thrower / stuck_to codes swapped."""
    out = dict(chunk)
    for k, axis in FIGHTER_AXIS.items():
        out[k] = np.flip(chunk[k], axis)
    itc = chunk["itc"].copy()
    itc[..., 3], itc[..., 4] = SWAP[itc[..., 3]], SWAP[itc[..., 4]]
    out["itc"] = itc
    return out


class SlotSet(nn.Module):
    """A set of slots (items or powers): shared per-slot network, masked by the present code, summed."""

    def __init__(self, floats, codes, id_size=0, id_dim=0, dim=128):
        super().__init__()
        self.cards = list(codes.values())
        self.offsets = torch.tensor(np.concatenate([[0], np.cumsum(self.cards)[:-1]]), dtype=torch.long)
        self.ids = nn.Embedding(id_size, id_dim) if id_size else None
        self.inp = nn.Linear(floats + sum(self.cards) + id_dim, dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, floats, codes, ids=None):
        hot = [F.one_hot(codes[..., k].long().clamp(0, c - 1), c) for k, c in enumerate(self.cards)]
        parts = [floats] + [h.to(floats.dtype) for h in hot]
        if self.ids is not None:
            parts.append(self.ids(ids.long()).to(floats.dtype))
        h = self.out(F.gelu(self.inp(torch.cat(parts, -1))))
        return (h * (codes[..., :1] > 0).to(h.dtype)).sum(-2)


class Encoder(nn.Module):
    """One token per tick from a batch of records already in the own fighter's view (fighter 0 = own)."""

    def __init__(self, width, legends, stages, slot_dim=128):
        super().__init__()
        n_fc = sum(FIGHTER_CODES.values())
        self.fc_cards = list(FIGHTER_CODES.values())
        self.legend = nn.Embedding(legends + 1, 32)
        self.stage = nn.Embedding(stages + 1, 16)
        self.level = nn.Embedding(16, 8)
        self.own_move, self.opp_move = nn.Embedding(MOVE_IDS, 64), nn.Embedding(MOVE_IDS, 64)
        self.own_power, self.opp_power = nn.Embedding(MOVE_IDS, 64), nn.Embedding(MOVE_IDS, 64)
        rel = 4  # offsets from both fighters
        self.items = SlotSet(len(ITEM_FLOATS) + rel, {k: v for k, v in ITEM_CODES.items() if k != "item_id"},
                             256, 16, slot_dim)
        self.powers = SlotSet(len(POWER_FLOATS) + rel, POWER_CODES, MOVE_IDS, 32, slot_dim)
        self.plats = SlotSet(len(PLAT_FLOATS), {k: v for k, v in PLAT_CODES.items() if k != "plat_id"}, 32, 8, 64)
        n_in = (2 * len(FIGHTER_FLOATS) + 2 * INPUT_BITS + len(WORLD_FLOATS) + 2 * n_fc + sum(WORLD_CODES.values())
                + 2 * 32 + 16 + 8 + 4 * 64 + 3 * slot_dim + 64)
        self.proj = nn.Linear(n_in, width)
        self.bits = 2 ** torch.arange(INPUT_BITS)

    def forward(self, b):
        ff, dt = b["ff"].float(), torch.float32
        own_xy, opp_xy = ff[..., 0, 1:3], ff[..., 1, 1:3]

        def rel(xy):  # slot offsets from both fighters, [..., S, 4]
            shape = xy.shape[:-2]
            return torch.cat([xy - own_xy.view(*shape, 1, 2), xy - opp_xy.view(*shape, 1, 2)], -1)

        itf = b["itf"].float()
        itc = b["itc"]
        items = self.items(torch.cat([itf, rel(itf[..., :2])], -1), torch.cat([itc[..., :1], itc[..., 2:]], -1), itc[..., 1])
        pwf = b["pwf"].float()
        pw_rel = torch.cat([rel(pwf[..., 0, :, :2]).unsqueeze(-3), rel(pwf[..., 1, :, :2]).unsqueeze(-3)], -3)
        powers = self.powers(torch.cat([pwf, pw_rel], -1), b["pwc"], b["pwid"])  # [..., 2, slot_dim]
        plc = b["plc"]
        plats = self.plats(b["plf"].float(), torch.cat([plc[..., :1], plc[..., 2:]], -1), plc[..., 1])
        mask = b["mask"].long()
        bits = ((mask[..., None] >> torch.arange(INPUT_BITS, device=mask.device)) & 1).to(dt)  # [..., 2, 10]
        fc = b["fc"]
        hot = [F.one_hot(fc[..., j, k].long().clamp(0, c - 1), c).to(dt) for j in range(2) for k, c in
               enumerate(self.fc_cards)]
        wc = b["wc"]
        hot += [F.one_hot(wc[..., k].long().clamp(0, c - 1), c).to(dt) for k, c in enumerate(WORLD_CODES.values())]
        static = b["static"].long()  # [B, 4]: own legend, opponent legend, stage, own level
        t = ff.shape[1]
        emb = torch.cat([self.legend(static[:, 0]), self.legend(static[:, 1]), self.stage(static[:, 2]),
                         self.level(static[:, 3].clamp(0, 15))], -1)[:, None].expand(-1, t, -1)
        move, power = b["move"].long(), b["power"].long()
        x = torch.cat([ff.flatten(-2), bits.flatten(-2), b["wf"].float(), *hot, emb.to(dt),
                       self.own_move(move[..., 0]), self.opp_move(move[..., 1]),
                       self.own_power(power[..., 0]), self.opp_power(power[..., 1]),
                       items, powers.flatten(-2), plats], -1)
        return self.proj(x)


def rope(positions, dim, base=10000.0):
    """cos, sin [len(positions), dim/2], computed in float64 (exact for the large tick counts of a live match)."""
    inv = 1.0 / (base ** (np.arange(0, dim, 2) / dim))
    angle = np.mod(np.asarray(positions, np.float64)[:, None] * inv[None], 2 * math.pi)
    return torch.from_numpy(np.cos(angle).astype(np.float32)), torch.from_numpy(np.sin(angle).astype(np.float32))


def rotate(x, cos, sin):
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


class Block(nn.Module):
    def __init__(self, width, heads, dropout=0.0):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, cos, sin, allowed):
        b, t, w = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        q, k = rotate(q, cos, sin).to(v.dtype), rotate(k, cos, sin).to(v.dtype)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=self.dropout if self.training else 0.0)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(b, t, w)))
        return x + self.drop(self.mlp(self.norm2(x)))

    def step(self, x, cos, sin, cache, slot, filled):
        """One new token [b, 1, w] at a ring-buffer slot; cache = (keys, values) [b, h, window, d] with rotated keys."""
        b, _, w = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, 1, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        q, k = rotate(q, cos, sin).to(v.dtype), rotate(k, cos, sin).to(v.dtype)
        keys, values = cache
        keys[:, :, slot], values[:, :, slot] = k[:, :, 0], v[:, :, 0]
        a = F.scaled_dot_product_attention(q, keys[:, :, :filled], values[:, :, :filled])
        x = x + self.out(a.transpose(1, 2).reshape(b, 1, w))
        return x + self.mlp(self.norm2(x))


class Policy(nn.Module):
    """Logits [B, T, chunk, 1024]: the held mask at t+1 .. t+chunk, for every tick t of the input."""

    def __init__(self, legends, stages, width=512, layers=8, heads=8, window=128, chunk=4, dropout=0.0):
        super().__init__()
        self.width, self.layers, self.heads, self.window, self.chunk = width, layers, heads, window, chunk
        self.encoder = Encoder(width, legends, stages)
        self.blocks = nn.ModuleList([Block(width, heads, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, chunk * MASKS)
        self._mask_cache = {}

    def config(self):
        return {"width": self.width, "layers": self.layers, "heads": self.heads, "window": self.window,
                "chunk": self.chunk}

    def allowed(self, t, device):
        key = (t, str(device))
        if key not in self._mask_cache:
            i = torch.arange(t, device=device)
            self._mask_cache[key] = (i[None] <= i[:, None]) & (i[None] > i[:, None] - self.window)
        return self._mask_cache[key]

    def forward(self, batch):
        h = self.encoder(batch)
        t = h.shape[1]
        cos, sin = (c.to(h.device) for c in rope(np.arange(t), self.width // self.heads))
        allowed = self.allowed(t, h.device)
        for block in self.blocks:
            h = block(h, cos, sin, allowed)
        logits = self.head(self.norm(h))
        return logits.view(*logits.shape[:2], self.chunk, MASKS)

    def new_cache(self, batch_size=1, device="cpu", dtype=torch.float32):
        d = self.width // self.heads
        return {"t": 0, "kv": [(torch.zeros(batch_size, self.heads, self.window, d, device=device, dtype=dtype),
                                torch.zeros(batch_size, self.heads, self.window, d, device=device, dtype=dtype))
                               for _ in self.blocks]}

    @torch.no_grad()
    def step(self, batch, cache):
        """Logits [B, chunk, 1024] for one new tick (batch tensors with T = 1), updating the cache in place.
        Identical to forward() over the whole match so far (see test_cache)."""
        h = self.encoder(batch)
        t = cache["t"]
        cos, sin = (c.to(h.device) for c in rope([t], self.width // self.heads))
        slot, filled = t % self.window, min(t + 1, self.window)
        for block, kv in zip(self.blocks, cache["kv"]):
            h = block.step(h, cos, sin, kv, slot, filled)
        cache["t"] = t + 1
        return self.head(self.norm(h))[:, 0].view(-1, self.chunk, MASKS)


def batch_tensors(chunks, device=None):
    """Stack per-chunk dicts (record slices in the own fighter's view, plus "static") into model tensors."""
    out = {k: torch.from_numpy(np.ascontiguousarray(np.stack([c[k] for c in chunks]))) for k in PER_TICK}
    out["static"] = torch.from_numpy(np.stack([c["static"] for c in chunks]).astype(np.int64))
    if device is not None:
        out = {k: v.to(device, non_blocking=True) for k, v in out.items()}
    return out


def chunk_of(rec, start, length, view):
    """Ticks [start, start + length) of a record in fighter `view`'s view, with the static ids."""
    c = {k: rec[k][start:start + length] for k in PER_TICK}
    if view == 1:
        c = swap_view(c)
    legends, levels = rec["legends"], rec["levels"]
    c["static"] = np.array([legends[view], legends[1 - view], rec["stage"], levels[view]], np.int64)
    return c


def test_cache(model, rec, ticks=400, view=0, atol=2e-4):
    """Cached one-tick steps must equal the full forward pass (max abs logit difference)."""
    model.eval()
    c = chunk_of(rec, 0, ticks, view)
    full = model(batch_tensors([c]))[0]
    cache = model.new_cache()
    steps = []
    for t in range(ticks):
        one = {k: v[t:t + 1] for k, v in c.items() if k != "static"}
        one["static"] = c["static"]
        steps.append(model.step(batch_tensors([one]), cache)[0])
    diff = (torch.stack(steps) - full).abs().max().item()
    return diff, diff < atol


class FastStep(nn.Module):
    """Inference-only twin of Policy.step, for live play: fewer, larger GPU operations per tick.

    At batch 1 on the Mac GPU a tick is bound by the number of operations launched, not arithmetic, so:
      * the encoder's one-hot codes and id embeddings are folded into lookup tables (a one-hot times a weight matrix
        is a row of it), and each slot network's output layer into the projection after the sum over slots — the same
        function, algebraically, with float rounding in a different order (max logit difference ~1e-5, test_fast);
      * one tick's inputs are packed on the CPU into a single float32 vector (pack) and sent to the device at once;
      * rotary tables are precomputed for MAX_TICKS positions (exact float64 angles, as rope());
      * several games can step together (one row of the packed batch each, each with its own tick count).
    """

    MAX_TICKS = 1 << 17  # 35 minutes of game time

    def __init__(self, model):
        super().__init__()
        e = model.encoder

        def f64(t):  # folding in float64 on the CPU (the Mac GPU has no float64)
            return t.detach().cpu().double()

        W = f64(e.proj.weight)
        self.width, self.heads, self.window, self.chunk = model.width, model.heads, model.window, model.chunk
        self.blocks, self.norm, self.head = model.blocks, model.norm, model.head
        n_fc, n_wc = sum(FIGHTER_CODES.values()), sum(WORLD_CODES.values())
        widths = [("floats", 2 * len(FIGHTER_FLOATS) + 2 * INPUT_BITS + len(WORLD_FLOATS)), ("hot", 2 * n_fc + n_wc),
                  ("legend_own", 32), ("legend_opp", 32), ("stage", 16), ("level", 8), ("own_move", 64),
                  ("opp_move", 64), ("own_power", 64), ("opp_power", 64), ("items", e.items.out.out_features),
                  ("powers_own", e.powers.out.out_features), ("powers_opp", e.powers.out.out_features),
                  ("plats", e.plats.out.out_features)]
        cols, start = {}, 0
        for name, n in widths:
            cols[name] = slice(start, start + n)
            start += n
        assert start == W.shape[1]

        def table(embedding, name):
            return f64(embedding.weight) @ W[:, cols[name]].T

        parts = [W[:, cols["hot"]].T, table(e.legend, "legend_own"), table(e.legend, "legend_opp"),
                 table(e.stage, "stage"), table(e.level, "level"), table(e.own_move, "own_move"),
                 table(e.opp_move, "opp_move"), table(e.own_power, "own_power"), table(e.opp_power, "opp_power")]
        self.main_offsets = np.cumsum([0] + [len(p) for p in parts])[:-1]  # hot, legends, stage, level, moves, powers
        self.register_buffer("main_table", torch.cat(parts).float())
        self.register_buffer("main_w", W[:, cols["floats"]].float())
        self.register_buffer("main_b", f64(e.proj.bias).float())
        self.n_floats = cols["floats"].stop
        self.sets = {}
        for name, slot, proj in (("items", e.items, ["items"]), ("powers", e.powers, ["powers_own", "powers_opp"]),
                                 ("plats", e.plats, ["plats"])):
            Wi = f64(slot.inp.weight)
            n_float = Wi.shape[1] - sum(slot.cards) - slot.ids.embedding_dim
            hot = Wi[:, n_float:n_float + sum(slot.cards)].T
            ids = f64(slot.ids.weight) @ Wi[:, n_float + sum(slot.cards):].T
            Wo, bo = f64(slot.out.weight), f64(slot.out.bias)
            A = torch.cat([W[:, cols[p]] @ Wo for p in proj], 1)  # [width, groups * dim]
            c = torch.stack([W[:, cols[p]] @ bo for p in proj])  # [groups, width]
            self.register_buffer(f"{name}_w", Wi[:, :n_float].float())
            self.register_buffer(f"{name}_b", f64(slot.inp.bias).float())
            self.register_buffer(f"{name}_table", torch.cat([hot, ids]).float())
            self.register_buffer(f"{name}_A", A.float())
            self.register_buffer(f"{name}_c", c.float())
            self.sets[name] = {"floats": n_float, "card_offsets": np.cumsum([0] + slot.cards[:-1]),
                               "cards": np.array(slot.cards), "id_offset": sum(slot.cards), "groups": len(proj)}
        d = self.width // self.heads
        cos, sin = rope(np.arange(self.MAX_TICKS), d)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)
        self.layout = self._layout()

    def _layout(self):
        """Slices of the packed vector: main floats and ids, then per slot set floats, ids and present flags."""
        spec = [("main_float", self.n_floats), ("main_idx", 30)]
        for name, k in (("items", K_ITEMS), ("powers", 2 * K_POW), ("plats", K_PLAT)):
            s = self.sets[name]
            spec += [(f"{name}_float", k * s["floats"]), (f"{name}_idx", k * (len(s["cards"]) + 1)), (f"{name}_mask", k)]
        out, start = {}, 0
        for name, n in spec:
            out[name] = slice(start, start + n)
            start += n
        self.size = start
        return out

    def _slot_idx(self, name, codes, ids):
        s = self.sets[name]
        codes = np.minimum(np.maximum(codes.astype(np.int64), 0), s["cards"] - 1) + s["card_offsets"]
        return np.concatenate([codes, ids.astype(np.int64)[..., None] + s["id_offset"]], -1)

    def pack(self, c):
        """One tick of a chunk_of() dict (T = 1, own view) as the packed float32 vector the device step reads."""
        ff = c["ff"][0].astype(np.float32)
        fc, mask, wc = c["fc"][0].astype(np.int64), c["mask"][0].astype(np.int64), c["wc"][0].astype(np.int64)
        bits = ((mask[:, None] >> np.arange(INPUT_BITS)) & 1).astype(np.float32)
        out = np.zeros(self.size, np.float32)
        L = self.layout
        out[L["main_float"]] = np.concatenate([ff.ravel(), bits.ravel(), c["wf"][0].astype(np.float32)])
        cards = np.array(list(FIGHTER_CODES.values()))
        fco = np.cumsum([0] + list(cards[:-1]))
        wcards = np.array(list(WORLD_CODES.values()))
        hot = np.concatenate([np.minimum(fc[0], cards - 1) + fco, np.minimum(fc[1], cards - 1) + fco + cards.sum(),
                              np.minimum(wc, wcards - 1) + np.cumsum([0] + list(wcards[:-1])) + 2 * cards.sum()])
        st, mo = c["static"], self.main_offsets
        out[L["main_idx"]] = np.concatenate([hot + mo[0], [st[0] + mo[1], st[1] + mo[2], st[2] + mo[3],
                                             min(max(int(st[3]), 0), 15) + mo[4], c["move"][0, 0] + mo[5],
                                             c["move"][0, 1] + mo[6], c["power"][0, 0] + mo[7], c["power"][0, 1] + mo[8]]])
        own, opp = ff[0, 1:3], ff[1, 1:3]

        def rel(xy):
            return np.concatenate([xy - own, xy - opp], -1)

        itf, itc = c["itf"][0].astype(np.float32), c["itc"][0]
        out[L["items_float"]] = np.concatenate([itf, rel(itf[:, :2])], -1).ravel()
        out[L["items_idx"]] = self._slot_idx("items", np.concatenate([itc[:, :1], itc[:, 2:]], -1), itc[:, 1]).ravel()
        out[L["items_mask"]] = itc[:, 0] > 0
        pwf, pwc = c["pwf"][0].astype(np.float32).reshape(-1, 5), c["pwc"][0].reshape(-1, 3)
        out[L["powers_float"]] = np.concatenate([pwf, rel(pwf[:, :2])], -1).ravel()
        out[L["powers_idx"]] = self._slot_idx("powers", pwc, c["pwid"][0].reshape(-1)).ravel()
        out[L["powers_mask"]] = pwc[:, 0] > 0
        plf, plc = c["plf"][0].astype(np.float32), c["plc"][0]
        out[L["plats_float"]] = plf.ravel()
        out[L["plats_idx"]] = self._slot_idx("plats", np.concatenate([plc[:, :1], plc[:, 2:]], -1), plc[:, 1]).ravel()
        out[L["plats_mask"]] = plc[:, 0] > 0
        return out

    def encode(self, x):
        """Tokens [B, width] from packed vectors [B, size]."""
        L, B = self.layout, x.shape[0]
        h = F.linear(x[:, L["main_float"]], self.main_w, self.main_b) + self.main_table[x[:, L["main_idx"]].long()].sum(1)
        for name, k in (("items", K_ITEMS), ("powers", 2 * K_POW), ("plats", K_PLAT)):
            s, g = self.sets[name], self.sets[name]["groups"]
            fl = x[:, L[f"{name}_float"]].view(B, k, s["floats"])
            idx = x[:, L[f"{name}_idx"]].long().view(B, k, -1)
            m = x[:, L[f"{name}_mask"]].view(B, g, k // g)
            G = F.gelu(F.linear(fl, getattr(self, f"{name}_w"), getattr(self, f"{name}_b"))
                       + getattr(self, f"{name}_table")[idx].sum(2))
            pooled = torch.einsum("bgk,bgkd->bgd", m, G.view(B, g, k // g, -1))
            h = h + F.linear(pooled.flatten(1), getattr(self, f"{name}_A")) + m.sum(2) @ getattr(self, f"{name}_c")
        return h

    def new_cache(self, batch_size=1, device="cpu", dtype=torch.float32):
        d = self.width // self.heads
        return {"t": torch.zeros(batch_size, dtype=torch.long, device=device),
                "kv": [(torch.zeros(batch_size, self.heads, self.window, d, device=device, dtype=dtype),
                        torch.zeros(batch_size, self.heads, self.window, d, device=device, dtype=dtype))
                       for _ in self.blocks]}

    @torch.no_grad()
    def step(self, x, cache, rows=None):
        """Logits [B, chunk, 1024] for packed ticks x [B, size]; rows = which cache rows they are (default all)."""
        B = x.shape[0]
        rows = torch.arange(B, device=x.device) if rows is None else rows
        t = cache["t"][rows]
        cos, sin = self.cos[t][:, None, None], self.sin[t][:, None, None]  # [B, 1, 1, d/2]
        slot = t % self.window
        valid = (torch.arange(self.window, device=x.device)[None] <= t[:, None])[:, None, None]  # [B, 1, 1, window]
        h = self.encode(x)[:, None]
        half = self.width // self.heads // 2
        for block, (keys, values) in zip(self.blocks, cache["kv"]):
            qkv = block.qkv(block.norm1(h)).view(B, 3, self.heads, 2 * half)
            qk = qkv[:, :2]
            a1, a2 = qk[..., :half], qk[..., half:]
            qk = torch.cat([a1 * cos - a2 * sin, a1 * sin + a2 * cos], -1).to(qkv.dtype)
            keys[rows, :, slot], values[rows, :, slot] = qk[:, 1], qkv[:, 2]
            a = F.scaled_dot_product_attention(qk[:, 0, :, None], keys[rows], values[rows], attn_mask=valid)
            h = h + block.out(a.view(B, 1, self.width))
            h = h + block.mlp(block.norm2(h))
        cache["t"][rows] = t + 1
        return self.head(self.norm(h))[:, 0].view(B, self.chunk, MASKS)


def test_fast(model, rec, ticks=400, view=0, device="cpu"):
    """FastStep against the full forward pass over the same ticks: max abs logit difference and argmax agreement."""
    model.eval()
    fast = FastStep(model).to(device)
    c = chunk_of(rec, 0, ticks, view)
    full = model.to(device)(batch_tensors([c], device))[0]
    cache = fast.new_cache(1, device)
    out = []
    for t in range(ticks):
        one = {k: v[t:t + 1] for k, v in c.items() if k != "static"}
        one["static"] = c["static"]
        out.append(fast.step(torch.from_numpy(fast.pack(one))[None].to(device), cache)[0])
    out = torch.stack(out)
    return (out - full).abs().max().item(), (out.argmax(-1) == full.argmax(-1)).float().mean().item()
