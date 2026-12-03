"""Entity policy with an exact finite temporal receptive field.

The same factual inputs feed entity attention and a parameter-matched pooled control.
No relative position features, timing gate, or world model. Private game tables are
bundled in checkpoints, never downloaded by the model or committed to this repository.
"""
from __future__ import annotations

import io
import json

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import state_v5 as v5
from .state_fields import COLUMNS, EXTRA_COLUMNS, V3_COLUMNS

SLOTS = (8, 4, 10)
FIRST_FOUR_POWERS = "first-four-engine-order-v1"
PER_TICK = (*v5.PER_TICK, "held")
SURFACES = 32
BUILD = "b4352ef2a1c9"
INPUT_PRECISION = "collector3-f32-v1"
LEGACY_LIVE_PRECISION = "pilot-live-f64-v1"
INPUT_PRECISIONS = (INPUT_PRECISION, LEGACY_LIVE_PRECISION)
INPUT_ABLATIONS = ("none", "loose-weapons", "opponent-buttons")
# WeaponCrate and the fifteen equippable item IDs in this recorder build.
WEAPON_ITEMS = (1, 102, 103, 106, 107, 115, 116, 118, 120, 123, 127, 130, 133, 143, 146, 165)


def check_input_precision(value):
    if value not in INPUT_PRECISIONS:
        raise ValueError(f"unsupported v6 input precision: {value!r}")
    return value


def build(t, state, status, items, powers, platforms, spawner, entity_ids, *, input_precision=INPUT_PRECISION):
    """Pack both training and live inputs through the collector's float32 boundary.

    World times must already be match-relative before this rounding, exactly as
    collector_dataset.world_arrays does before writing NPZ. Legacy precision is
    only for explicitly reproducing the completed pilot's deployed inputs.
    """
    check_input_precision(input_precision)
    if input_precision == INPUT_PRECISION:
        state = np.asarray(state, dtype=np.float32)
        status = {name: np.asarray(value, dtype=np.float32) for name, value in status.items()}
        items, powers, platforms, spawner = (np.asarray(a, dtype=np.float32)
                                            for a in (items, powers, platforms, spawner))
    rec = v5.build(t, state, status, items, powers, platforms, spawner, entity_ids, slots=SLOTS)
    rec["held"] = np.stack([np.nan_to_num(status[n], nan=-1) for n in ("held_kind", "held_slot")], -1).astype(np.int16)
    return rec


def validate_record(z, vocab, assets, *, first_four_powers=False):
    for key, expected in (("fields", v5.FIELDS), ("item_fields", v5.ITEM_FIELDS),
                          ("power_fields", v5.POWER_FIELDS), ("platform_fields", v5.PLATFORM_FIELDS),
                          ("spawner_fields", v5.SPAWNER_FIELDS)):
        if key not in z or list(z[key].astype(str)) != expected:
            raise ValueError(f"v6 needs collector-3 {key}")
    required = set(EXTRA_COLUMNS.values()) | set(V3_COLUMNS.values()) | set(COLUMNS.values())
    missing = required - set(z["raw_fields"].astype(str))
    if missing:
        raise ValueError(f"missing recorded fighter fields: {sorted(missing)}")
    report = json.loads(str(z["report"]))
    if first_four_powers and report.get("diagnostic_only") is not True:
        raise ValueError("the first-four rule applies only to evaluation recordings")
    if assets["build"] not in report.get("build", ""):
        raise ValueError(f"game tables do not match recording build: {report.get('build')}")
    stage = v5.norm(report["stage"])
    geometry = assets["stages"].get(stage)
    if geometry is None:
        raise ValueError(f"no geometry for stage {stage}")
    camera = report.get("level_rects", {}).get("_-A5B")
    if camera is not None and not np.allclose(camera, geometry["camera"], atol=.1):
        raise ValueError(f"geometry camera mismatch for {stage}")
    order = sorted(report["entities"], key=int)
    names = [v5.norm(report["entities"][k]) for k in order]
    if any(n not in assets["legends"] or n not in vocab["legends"] for n in names):
        raise ValueError(f"missing legend/weapon mapping: {names}")
    if "item_count" in z and np.any(z["item_count"] > SLOTS[0]):
        raise ValueError("item recorder overflow: recollect with more slots")
    if not first_four_powers and "power_count" in z and np.any(z["power_count"] > SLOTS[1]):
        raise ValueError("power recorder overflow: recollect with more slots")
    return report, order, names, stage


def record_from_npz(data, vocab, assets, *, first_four_powers=False):
    source = io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else data
    with np.load(source, allow_pickle=False) as z:
        report, order, names, stage = validate_record(z, vocab, assets, first_four_powers=first_four_powers)
        fields = {**COLUMNS, **EXTRA_COLUMNS, **V3_COLUMNS}
        index = {str(n): i for i, n in enumerate(z["raw_fields"])}
        raw = z["raw"]
        # Keep missing held-item values intact; build handles the same numeric
        # conversion for stored training samples and raw bridge requests.
        status = {n: raw[..., index[col]] for n, col in fields.items()}
        rec = build(z["t_ms"], z["state"], status, z["items"], z["powers"], z["platforms"], z["spawner"],
                    [int(k) for k in order])
        rec["legends"] = np.array([vocab["legends"].index(n) + 1 for n in names], np.int16)
        rec["stage"] = np.int16(vocab["stages"].index(stage) + 1)
        rec["game_seed"] = report.get("seed")
        rec["levels"] = np.array([int((report.get("difficulty") or {}).get(k) or 0) for k in order], np.int16)
        for name in ("expert", "outcome"):
            if name in z:
                rec[name] = z[name].astype(np.int16)
        return rec


def chunk_of(rec, start, length, view):
    c = v5.chunk_of(rec, start, length, view)
    c["held"] = rec["held"][start:start + length, ::-1 if view else 1].copy()
    return c


def batch_tensors(chunks, device=None):
    out = {k: torch.from_numpy(np.ascontiguousarray(np.stack([c[k] for c in chunks]))) for k in PER_TICK}
    out["static"] = torch.from_numpy(np.stack([c["static"] for c in chunks]).astype(np.int64))
    return {k: v.to(device, non_blocking=True) for k, v in out.items()} if device else out


def windows_for(history, layers):
    if history < 1 or layers < 1:
        raise ValueError("history and layers must be positive")
    q, r = divmod(history - 1, layers)
    return tuple(1 + q + (i < r) for i in range(layers))


class TokenMLP(nn.Module):
    def __init__(self, floats, cards, width, id_size=0, id_dim=32):
        super().__init__()
        self.cards = list(cards)
        self.ids = nn.Embedding(id_size, id_dim) if id_size else None
        self.net = nn.Sequential(nn.Linear(floats + sum(cards) + (id_dim if id_size else 0), width),
                                 nn.GELU(), nn.Linear(width, width))

    def forward(self, floats, codes, ids=None):
        parts = [floats.float()]
        parts += [F.one_hot(codes[..., i].long().clamp(0, n - 1), n).float() for i, n in enumerate(self.cards)]
        if self.ids is not None:
            parts.append(self.ids(ids.long()).float())
        return self.net(torch.cat(parts, -1))


class EntityBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x, present):
        n, s, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(n, s, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=present[:, None, None, :])
        x = x + self.out(h.transpose(1, 2).reshape(n, s, d))
        return x + self.mlp(self.norm2(x))


class Encoder(nn.Module):
    def __init__(self, vocab, assets, width=512, entity_width=256, entity_layers=2, entity_heads=8, variant="entity",
                 input_ablation="none"):
        super().__init__()
        self.variant = variant
        if input_ablation not in INPUT_ABLATIONS:
            raise ValueError(f"unknown input ablation {input_ablation}")
        self.input_ablation = input_ablation
        if input_ablation == "loose-weapons":
            weapon_items = torch.zeros(v5.ITEM_CODES["item_id"], dtype=torch.bool)
            weapon_items[list(WEAPON_ITEMS)] = True
            self.register_buffer("weapon_items", weapon_items)
        d = entity_width
        weapons = assets["weapons"]
        lut = torch.zeros(len(vocab["legends"]) + 1, 2, dtype=torch.long)
        for i, n in enumerate(vocab["legends"], 1):
            lut[i] = torch.tensor([weapons.index(w) for w in assets["legends"][n]])
        self.register_buffer("weapon_lut", lut)
        self.legend = nn.Embedding(len(vocab["legends"]) + 1, 32)
        self.weapon = nn.Embedding(len(weapons), 32)
        self.move = nn.Embedding(v5.MOVE_IDS, 64)
        self.power = nn.Embedding(v5.MOVE_IDS, 64)
        self.stage = nn.Embedding(len(vocab["stages"]) + 1, 16)
        self.level = nn.Embedding(16, 8)
        self.role = nn.Embedding(2, d)
        self.kind = nn.Embedding(6, d)
        self.fighter = TokenMLP(len(v5.FIGHTER_FLOATS) + v5.INPUT_BITS + 192, list(v5.FIGHTER_CODES.values()), d)
        self.items = TokenMLP(len(v5.ITEM_FLOATS), list(v5.ITEM_CODES.values()), d)
        self.powers = TokenMLP(len(v5.POWER_FLOATS), list(v5.POWER_CODES.values()), d, v5.MOVE_IDS)
        self.platforms = TokenMLP(len(v5.PLAT_FLOATS), list(v5.PLAT_CODES.values()), d)
        types = sorted({c["type"] for g in assets["stages"].values() for c in g["collisions"]})
        self.surfaces = TokenMLP(6, [len(types)], d)
        self.world = TokenMLP(len(v5.WORLD_FLOATS) + 24, list(v5.WORLD_CODES.values()), d)
        geom = torch.zeros(len(vocab["stages"]) + 1, SURFACES, 9)
        for i, n in enumerate(vocab["stages"], 1):
            cs = assets["stages"][n]["collisions"]
            if len(cs) > SURFACES:
                raise ValueError(f"too many surfaces for {n}")
            for j, c in enumerate(cs):
                geom[i, j] = torch.tensor([1, *(c[k] / 1000 for k in ("x1", "y1", "x2", "y2")),
                                          *c["normal"], types.index(c["type"]), c.get("plat_id", -1)])
        self.register_buffer("geometry", geom)
        if variant == "entity":
            self.blocks = nn.ModuleList([EntityBlock(d, entity_heads) for _ in range(entity_layers)])
            self.readout = nn.Linear(3 * d, width)
        elif variant == "pooled":
            # Each object gets its own MLP, then category sums precede interaction.
            # Extra dense capacity matches the entity encoder's trainable parameter count.
            self.readout = nn.Linear(8 * d, width)
            wanted = entity_layers * sum(p.numel() for p in EntityBlock(d, entity_heads).parameters()) - 5 * d * width
            hidden = max(1, round((wanted - width) / (2 * width + 1)))
            self.control_mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))
        else:
            raise ValueError(variant)

    def tokens(self, b):
        ff, static = b["ff"].float(), b["static"].long()
        batch, ticks = ff.shape[:2]
        legend = static[:, :2, None].transpose(1, 2).expand(-1, ticks, -1)
        kind, slot = b["held"].long().unbind(-1)
        equipped = self.weapon_lut[legend, (slot - 1).clamp(0, 1)]
        weapon = torch.where((kind == 1) & ((slot == 1) | (slot == 2)), equipped,
                             torch.where(kind == 0, 1, torch.where(kind == 2, 2, 0)))
        buttons = b["mask"]
        if self.input_ablation == "opponent-buttons":
            # Both training windows and live ticks are ordered [self, opponent].
            buttons = torch.stack((buttons[..., 0], torch.zeros_like(buttons[..., 1])), dim=-1)
        bits = ((buttons.long()[..., None] >> torch.arange(10, device=ff.device)) & 1).float()
        fighters = self.fighter(torch.cat([ff, bits, self.legend(legend), self.weapon(weapon),
                                           self.move(b["move"].long()), self.power(b["power"].long())], -1), b["fc"])
        fighters = fighters + self.role.weight
        item_codes, item_floats = b["itc"], b["itf"]
        if self.input_ablation == "loose-weapons":
            item_state = item_codes[..., 2]
            # Keep weapons in flight (1) and their post-hit disappearance (6).
            hidden = self.weapon_items[item_codes[..., 1].long()] & (item_state != 1) & (item_state != 6)
            item_codes = item_codes.masked_fill(hidden[..., None], 0)
            item_floats = item_floats.masked_fill(hidden[..., None], 0)
        it = self.items(item_floats, item_codes)
        pw = self.powers(b["pwf"], b["pwc"], b["pwid"]) + self.role.weight[:, None, :]
        pl = self.platforms(b["plf"], b["plc"])
        geo = self.geometry[static[:, 2]][:, None].expand(-1, ticks, -1, -1)
        dynamic = geo[..., 8] >= 0
        matches = (geo[..., 8, None] == b["plc"][..., None, :, 1]) & (b["plc"][..., None, :, 0] > 0)
        offset = torch.einsum("btsk,btkd->btsd", matches.float(), b["plf"].float())
        endpoints = geo[..., 1:5] + offset.repeat(1, 1, 1, 2)
        surface = self.surfaces(torch.cat([endpoints, geo[..., 5:7]], -1), geo[..., 7:8])
        sf_present = (geo[..., 0] > 0) & (~dynamic | matches.any(-1))
        st = torch.cat([self.stage(static[:, 2]), self.level(static[:, 3].clamp(0, 15))], -1)
        world = self.world(torch.cat([b["wf"].float(), st[:, None].expand(-1, ticks, -1)], -1), b["wc"])[..., None, :]
        parts = [fighters, world, it, pw.flatten(-3, -2), pl, surface]
        masks = [ff[..., 0] > 0, torch.ones(batch, ticks, 1, device=ff.device, dtype=torch.bool),
                 item_codes[..., 0] > 0, (b["pwc"][..., 0] > 0).flatten(-2), b["plc"][..., 0] > 0, sf_present]
        parts = [p + self.kind.weight[i] for i, p in enumerate(parts)]
        return parts, masks

    def forward(self, b):
        parts, masks = self.tokens(b)
        if self.variant == "pooled":
            groups = [parts[0] * masks[0][..., None], parts[1]]
            groups += [(p * m[..., None]).sum(-2, keepdim=True) for p, m in zip(parts[2:3], masks[2:3])]
            pw = parts[3].unflatten(-2, (2, SLOTS[1]))
            pm = masks[3].unflatten(-1, (2, SLOTS[1]))
            groups += [(pw * pm[..., None]).sum(-2)]
            groups += [(p * m[..., None]).sum(-2, keepdim=True) for p, m in zip(parts[4:], masks[4:])]
            h = self.readout(torch.cat(groups, -2).flatten(-2))
            return h + self.control_mlp(h)
        x, present = torch.cat(parts, -2), torch.cat(masks, -1)
        batch, ticks, slots, width = x.shape
        x = x.reshape(batch * ticks, slots, width)
        for block in self.blocks:
            x = block(x, present.reshape(batch * ticks, slots))
        return self.readout(x[:, :3].reshape(batch, ticks, 3 * width))


class Policy(nn.Module):
    def __init__(self, vocab, assets, width=512, layers=8, heads=8, history=32, chunk=4,
                 entity_width=256, entity_layers=2, entity_heads=8, variant="entity", input_ablation="none"):
        super().__init__()
        if width % heads or (width // heads) % 2 or entity_width % entity_heads:
            raise ValueError("attention head dimensions must divide width (temporal head dimension must be even)")
        self.vocab, self.assets = vocab, assets
        self.input_precision = INPUT_PRECISION
        self._config = dict(width=width, layers=layers, heads=heads, history=history, chunk=chunk,
                            entity_width=entity_width, entity_layers=entity_layers, entity_heads=entity_heads, variant=variant)
        if input_ablation != "none":
            self._config["input_ablation"] = input_ablation
        self.width, self.heads, self.history, self.chunk = width, heads, history, chunk
        self.windows = windows_for(history, layers)
        self.encoder = Encoder(vocab, assets, width, entity_width, entity_layers, entity_heads, variant, input_ablation)
        self.blocks = nn.ModuleList([v5.Block(width, heads) for _ in range(layers)])
        self.norm, self.head = nn.LayerNorm(width), nn.Linear(width, chunk * v5.MASKS)
        self._masks = {}

    def config(self):
        return dict(self._config)

    def hidden(self, batch):
        """Temporal features shared by the action head and the PPO value head."""
        h = self.encoder(batch)
        t = h.shape[1]
        cos, sin = (c.to(h.device) for c in v5.rope(np.arange(t), self.width // self.heads))
        for block, window in zip(self.blocks, self.windows):
            key = (t, window, str(h.device))
            if key not in self._masks:
                i = torch.arange(t, device=h.device)
                self._masks[key] = (i[None] <= i[:, None]) & (i[None] > i[:, None] - window)
            h = block(h, cos, sin, self._masks[key])
        return self.norm(h)

    def forward(self, batch):
        return self.head(self.hidden(batch)).unflatten(-1, (self.chunk, v5.MASKS))

    def new_cache(self, batch_size=1, device="cpu", dtype=torch.float32):
        shape = (batch_size, self.heads)
        return {"t": 0, "kv": [(torch.zeros(*shape, w, self.width // self.heads, device=device, dtype=dtype),
                                 torch.zeros(*shape, w, self.width // self.heads, device=device, dtype=dtype)) for w in self.windows]}

    @torch.no_grad()
    def step(self, batch, cache):
        h, t = self.encoder(batch), cache["t"]
        cos, sin = (c.to(h.device) for c in v5.rope([t], self.width // self.heads))
        for block, kv, w in zip(self.blocks, cache["kv"], self.windows):
            h = block.step(h, cos, sin, kv, t % w, min(t + 1, w))
        cache["t"] += 1
        return self.head(self.norm(h))[:, 0].unflatten(-1, (self.chunk, v5.MASKS))


def load_checkpoint(ckpt):
    if ckpt.get("format") != "v6":
        raise ValueError("expected a v6 checkpoint; v5 weights cannot initialize this architecture")
    precision = check_input_precision(ckpt.get("input_precision", INPUT_PRECISION))
    model = Policy(ckpt["vocab"], ckpt["assets"], **ckpt["config"])
    model.input_precision = precision
    model.load_state_dict(ckpt["model"])
    return model.eval()
