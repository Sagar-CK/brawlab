"""Policy server for the offline arena: the trained v6 state policy plays one fighter, one 16 ms tick at a time.

The arena writes <instance>/policy/req.bin for every simulation step from match start and waits until resp.bin
echoes the step's sequence number with an input mask (lockstep, independent of wall-clock speed). Per tick it
logs the chosen mask, top-5 classes with probabilities, entropy, and decision time to <stem>.policy.npz.

Usage: python -m brawl_lab.state_play --bridge ~/BrawlLabState/arena/BrawlhallaAirA1/policy \
           --checkpoint runs/RUN/policy-best.pt [--as-level 8] [--mode sample|argmax] [--temperature 1.0]
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import struct
import time
from pathlib import Path

import numpy as np
import torch

from . import state_v5, state_v6
from .collector_dataset import FIELDS, TIME_FIELDS
from .state_fields import COLUMNS, V3_COLUMNS

MAGIC = 0x31504C42   # request v1: the fields below
MAGIC2 = 0x32504C42  # request v2: v1 plus the raw state_fields.COLUMNS values per entity, legend names and stage
MAGIC3 = 0x33504C42  # request v3: v2 plus facing and the held item per entity (inputs v4)
MAGIC4 = 0x34504C42  # request v4: v3 plus state_fields.V3_COLUMNS per entity, then the world block
REQUEST_COLUMNS = {2: list(COLUMNS), 3: list(COLUMNS) + ["facing_left", "held_kind", "held_slot"]}
REQUEST_COLUMNS[4] = REQUEST_COLUMNS[3] + list(V3_COLUMNS)
# World block of request v4 = the recorder's v3 WORLD constants (recorder_v3_world.py): K_ITEMS slots of 18 item
# fields, per entity K_POW slots of 8 power fields, K_PLAT slots of 4 platform fields, 12 spawner fields.
WORLD = {"K_ITEMS": 8, "ITEM": 18, "K_POW": 4, "POW": 8, "K_PLAT": 10, "PLAT": 4, "SPAWN": 12}
HEAD = struct.Struct("<iiiidiii")  # magic, seq, kind, match, created_ms, t, policy index, n entities
ENTITY = struct.Struct("<iBdddddiIi")  # id, present, x, y, vx, vy, damage, life_state, held mask, bot difficulty
ENTITY_V = {v: struct.Struct("<iBdddddiIi" + "d" * len(cols)) for v, cols in REQUEST_COLUMNS.items()}
LENGTH = struct.Struct("<i")
TAIL = struct.Struct("<i")
RESP = struct.Struct("<iIi")


def parse(blob):
    """Decoded request, or None if the file is mid-write (size, magic or trailing sequence number disagree)."""
    if len(blob) < HEAD.size + TAIL.size:
        return None
    magic, seq, kind, match, created_ms, t, index, n = HEAD.unpack_from(blob, 0)
    if magic == MAGIC:
        if len(blob) != HEAD.size + n * ENTITY.size + TAIL.size:
            return None
        if TAIL.unpack_from(blob, HEAD.size + n * ENTITY.size)[0] != seq:
            return None
        entities = [ENTITY.unpack_from(blob, HEAD.size + i * ENTITY.size) for i in range(n)]
        return {"seq": seq, "kind": kind, "match": match, "created_ms": created_ms, "t": t, "index": index,
                "entities": entities, "version": 1}
    version = {MAGIC2: 2, MAGIC3: 3, MAGIC4: 4}.get(magic)
    if version is None or n < 0 or n > 8:
        return None
    entity = ENTITY_V[version]
    try:
        rows = [entity.unpack_from(blob, HEAD.size + i * entity.size) for i in range(n)]
        pos, names = HEAD.size + n * entity.size, []
        for _ in range(n + 1):  # each fighter's legend, then the stage
            (size,) = LENGTH.unpack_from(blob, pos)
            if size < 0 or pos + LENGTH.size + size > len(blob):
                return None
            names.append(blob[pos + LENGTH.size:pos + LENGTH.size + size].decode("utf-8"))
            pos += LENGTH.size + size
        world = None
        if version >= 4:
            world, pos = parse_world(blob, pos, n)
        # The game overwrites the request file in place without truncating it, so a shorter request (shorter legend or
        # stage names than an earlier match) leaves old bytes after the tail: ignore them; head and tail seq must agree.
        if pos + TAIL.size > len(blob) or TAIL.unpack_from(blob, pos)[0] != seq:
            return None
    except (struct.error, UnicodeDecodeError, ValueError):
        return None
    return {"seq": seq, "kind": kind, "match": match, "created_ms": created_ms, "t": t, "index": index,
            "entities": [r[:10] for r in rows], "columns": [r[10:] for r in rows], "column_names": REQUEST_COLUMNS[version],
            "legends": names[:n], "stage": names[n], "version": version, "world": world}


def parse_world(blob, pos, n):
    """The world block: arrays with a leading present channel, like brawl_lab.collector_dataset (absolute times)."""
    def slots(count, width):
        nonlocal pos
        out = np.zeros((count, width + 1), np.float64)
        for k in range(count):
            out[k, 0] = blob[pos]
            out[k, 1:] = np.frombuffer(blob, "<f8", width, pos + 1)
            pos += 1 + 8 * width
        return out
    n_items = blob[pos]; pos += 1
    items = slots(WORLD["K_ITEMS"], WORLD["ITEM"])
    powers, n_powers = [], []
    for _ in range(n):
        n_powers.append(blob[pos]); pos += 1
        powers.append(slots(WORLD["K_POW"], WORLD["POW"]))
    n_plat = blob[pos]; pos += 1
    platforms = slots(WORLD["K_PLAT"], WORLD["PLAT"])
    spawner = np.frombuffer(blob, "<f8", WORLD["SPAWN"], pos).copy(); pos += 8 * WORLD["SPAWN"]
    return {"item_count": n_items, "items": items, "power_count": np.array(n_powers), "powers": np.stack(powers),
            "platform_count": n_plat, "platforms": platforms, "spawner": spawner}, pos


class Player:
    """Shared match state tracking and sidecar logging for lockstep policy servers."""

    def __init__(self, model, vocab, window, as_level, mode, temperature, rng, lives=3, script=None, change_weight=1.0,
                 inputs="v6", input_vocab=None, dump=False):
        self.model, self.window, self.as_level, self.change_weight = model, window, as_level, change_weight
        self.mode, self.temperature, self.rng, self.lives, self.script = mode, temperature, rng, lives, script
        self.inputs, self.input_vocab, self.dump = inputs, input_vocab, dump
        self.device = next(model.parameters()).device if model is not None else "cpu"
        self.masks = np.array(list(vocab), dtype=np.int64)
        self.prev_life, self.kos = {}, {}
        self.log = {"t": [], "mask": [], "top_masks": [], "top_probs": [], "entropy": [], "p_current": [], "ms": []}
        self.dump_world = False

    def row(self, entities):
        state = np.full((1, len(entities), len(FIELDS)), np.nan, dtype=np.float32)
        for j, (eid, present, x, y, vx, vy, damage, life, mask, _) in enumerate(entities):
            if self.prev_life.get(eid) == 0 and life in (3, 7):  # same KO rule as the collector's log
                self.kos[eid] = self.kos.get(eid, 0) + 1
            self.prev_life[eid] = life
            stocks = self.lives - self.kos.get(eid, 0)
            if present:
                state[0, j] = [x, y, vx, vy, damage, life, mask, mask, stocks]
            else:
                state[0, j, 7:] = [mask, stocks]
        return state

    def save(self, path, meta):
        if not self.log["t"]:
            return
        arrays = {k: np.array(v) for k, v in self.log.items()}
        path.parent.mkdir(parents=True, exist_ok=True)  # the game creates matches/ only after the end message
        np.savez_compressed(path, meta=json.dumps({**meta, "sampling_seed": getattr(self, "sampling_seed", None)}), **arrays)


class PlayerV5(Player):
    """Policy v5 (brawl_lab.state_v5): one cached step per tick, so each decision costs one token, not a window.

    Needs request v4 (the world block). The request's t is match-relative but its world times are absolute game
    times, while training used match-relative times throughout (brawl_lab.collector_dataset), so the match start is
    recovered: at t = 0 the first weapon spawn is due exactly FIRST_WEAPON_MS later (all 79,527 collector-3 matches
    sampled agree), and an item's creation time equals the tick it first appears on, which double-checks it."""

    FIRST_WEAPON_MS = 6750

    def __init__(self, model, vocab, as_level, mode, temperature, rng, lives=3, commit=1, dump=False, fast=None,
                 stepper=None, input_precision=None, first_four_powers=False):
        super().__init__(model, list(range(state_v5.MASKS)), 0, as_level, mode, temperature, rng, lives, inputs="v5",
                         dump=dump)
        self.vocab, self.commit, self.plan = vocab, commit, []
        self.dump = dump
        self.log.pop("features", None)
        self.log.pop("ids", None)
        self.api = state_v6 if isinstance(model, state_v6.Policy) else state_v5
        self.first_four_powers = first_four_powers
        if first_four_powers and (self.api is not state_v6 or not dump or commit != 1):
            raise ValueError("first-four powers needs a v6 per-tick evaluation with recorded inputs")
        if first_four_powers:
            self.log["power_overflow"] = []
        if self.api is state_v6:
            self.input_precision = state_v6.check_input_precision(
                input_precision if input_precision is not None else model.input_precision)
        else:
            if input_precision is not None:
                raise ValueError("input_precision is only supported for v6")
            self.input_precision = None
        # fast: a state_v5.FastStep (folded encoder, one packed transfer; stepper may be its compiled step)
        self.fast, self.stepper = fast, stepper or (fast.step if fast is not None else None)
        self.cache = (fast or model).new_cache(1, self.device)
        self.offset, self.offset_checks = None, {"items": 0, "mismatches": 0}
        self.legends = {n: i + 1 for i, n in enumerate(vocab["legends"])}
        self.stages = {n: i + 1 for i, n in enumerate(vocab["stages"])}

    def relative_world(self, world, t):
        """World arrays with absolute times made match-relative, as collector_dataset.world_arrays does."""
        items, spawner = world["items"].copy(), world["spawner"].copy()
        item_fields, spawn_fields = state_v5.ITEM_FIELDS, ["present"] + state_v5.SPAWNER_FIELDS
        if self.offset is None and t == 0:
            nxt = spawner[state_v5.SPAWNER_FIELDS.index("weapon_next")]
            if nxt > 0:
                self.offset = nxt - self.FIRST_WEAPON_MS
        created = items[:, item_fields.index("created")]
        for k in np.nonzero((items[:, 0] > 0) & (created > 0))[0]:
            if created[k] - (self.offset or 0) > t - 16:  # appeared on this tick: created = now
                implied = created[k] - t
                if self.offset is None:
                    self.offset = implied
                self.offset_checks["items"] += 1
                self.offset_checks["mismatches"] += int(abs(implied - self.offset) > 16)
        offset = self.offset or 0
        for k, name in enumerate(item_fields):
            if name in TIME_FIELDS:
                items[:, k] = np.where(items[:, k] > 0, items[:, k] - offset, items[:, k])
        for k, name in enumerate(state_v5.SPAWNER_FIELDS):
            if name in TIME_FIELDS:
                spawner[k] = spawner[k] - offset if spawner[k] > 0 else spawner[k]
        return items, world["powers"], world["platforms"], spawner

    def save(self, path, meta):
        extra = {"input_precision": self.input_precision} if self.api is state_v6 else {}
        if self.first_four_powers:
            extra["power_overflow_rule"] = state_v6.FIRST_FOUR_POWERS
        super().save(path, {**meta, **extra, "match_start_offset": self.offset, "offset_checks": self.offset_checks})

    def step(self, request):
        start = time.perf_counter()
        if request.get("version", 1) < 4 or request.get("world") is None:
            raise SystemExit("a v5 checkpoint needs the arena build that sends request v4 (scripts/make_arena_v3.py)")
        entities, index, t = request["entities"], request["index"], request["t"]
        status = {name: np.array([[c[k] for c in request["columns"]]], dtype=np.float64)
                  for k, name in enumerate(request["column_names"])}
        items, powers, platforms, spawner = self.relative_world(request["world"], t)
        power_overflow = False
        if self.api is state_v6:
            if (state_v5.norm(request["stage"]) not in self.model.assets["stages"] or
                    any(state_v5.norm(n) not in self.model.assets["legends"] for n in request["legends"])):
                raise ValueError("v6 live stage/legend missing from checkpoint's game tables")
            counts = request["world"]["power_count"]
            power_overflow = bool(np.any(counts > state_v6.SLOTS[1]))
            if request["world"]["item_count"] > state_v6.SLOTS[0] or (power_overflow and not self.first_four_powers):
                raise ValueError("live recorder overflow: increase recorder slots before using v6")
            if power_overflow:
                # The wire already holds the first four powers per fighter in engine order.
                self.log["power_overflow"].append((int(t), *map(int, counts)))
        rec = self.api.build(np.array([t]), self.row(entities), status, items[None], powers[None], platforms[None],
                             spawner[None], [int(e[0]) for e in entities],
                             **({"input_precision": self.input_precision} if self.api is state_v6 else {}))
        rec["legends"] = np.array([self.legends.get(state_v5.norm(n), 0) for n in request["legends"]], np.int16)
        rec["stage"] = np.int16(self.stages.get(state_v5.norm(request["stage"]), 0))
        rec["levels"] = np.array([self.as_level if j == index else 0 for j in range(len(entities))], np.int16)
        chunk = self.api.chunk_of(rec, 0, 1, index)
        if self.dump and (t < 2048 or t % 2048 == 0 or power_overflow):
            self.log.setdefault("input_t", []).append(t)
            for name, value in chunk.items():
                self.log.setdefault("input_" + name, []).append(np.array(value, copy=True))
        current = int(entities[index][8]) & 1023
        with torch.inference_mode():
            if self.fast is not None:
                x = torch.from_numpy(self.fast.pack(chunk))[None].to(self.device)
                logits = self.stepper(x, self.cache)[0].cpu()
            else:
                logits = self.model.step(self.api.batch_tensors([chunk], self.device), self.cache)[0].cpu()
        logits = logits.double().numpy()
        z = logits[0] / max(self.temperature, 1e-6)
        p = np.exp(z - z.max())
        p /= p.sum()
        if self.plan:
            mask = self.plan.pop(0)
        else:
            mask = int(p.argmax() if self.mode == "argmax" else self.rng.choice(len(p), p=p))
            self.plan = [int(logits[k].argmax()) for k in range(1, min(self.commit, logits.shape[0]))]
        order = np.argsort(-p)[:5]
        nz = p[p > 0]
        for key, value in (("t", t), ("mask", mask), ("top_masks", [int(i) for i in order]),
                           ("top_probs", [float(p[i]) for i in order]), ("entropy", float(-(nz * np.log(nz)).sum())),
                           ("p_current", float(p[current])), ("ms", (time.perf_counter() - start) * 1e3)):
            self.log[key].append(value)
        return mask


def load_v5(ckpt):
    cfg = ckpt["config"]
    model = state_v5.Policy(len(ckpt["vocab"]["legends"]), len(ckpt["vocab"]["stages"]), cfg["width"], cfg["layers"],
                            cfg["heads"], cfg["window"], cfg["chunk"])
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def load_model(checkpoint, threads):
    torch.set_num_threads(threads)
    ckpt = torch.load(checkpoint, map_location="cpu")
    if ckpt.get("format") == "v6":
        return state_v6.load_checkpoint(ckpt), ckpt["vocab"], ckpt["config"]["history"], ckpt.get("step"), 1.0, "v6", None
    if ckpt.get("format") == "v5":
        return load_v5(ckpt), ckpt["vocab"], ckpt["config"]["window"], ckpt.get("step"), 1.0, "v5", None
    raise ValueError(f"unsupported checkpoint format: {ckpt.get('format')!r}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bridge", type=Path, required=True, help="<instance>/policy directory of an arena copy")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--script", type=Path, help="Replay the masks of an earlier .policy.npz instead of a model")
    parser.add_argument("--as-level", type=int, default=8, help="Difficulty token for the controlled fighter")
    parser.add_argument("--mode", choices=["sample", "argmax"], default="sample")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0, help="Sampling seed; each match uses (seed, match number)")
    parser.add_argument("--lives", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="cpu", help="cpu or mps (the Mac GPU: about 17x faster for the 93M model)")
    parser.add_argument("--idle-exit", type=float, default=0, help="Exit after this many seconds without requests")
    parser.add_argument("--dump-features", action="store_true", help="Also save the live features and ids per tick")
    parser.add_argument("--first-four-powers", action="store_true", help="Audit a v6 evaluation using the first four active powers per fighter")
    parser.add_argument("--dump-world", action="store_true", help="Also save the request-v4 world block per tick")
    parser.add_argument("--commit", type=int, default=1, help="v5: play the chunk heads' next masks for this many ticks")
    parser.add_argument("--v6-input-precision", choices=state_v6.INPUT_PRECISIONS,
                        help="v6 input conversion; default matches training. pilot-live-f64-v1 explicitly reproduces the old pilot.")
    parser.add_argument("--v5-step", choices=["compiled", "fast", "plain"], default="compiled",
                        help="v5 inference: FastStep compiled (default), FastStep eager, or Policy.step (reference)")
    parser.add_argument("--warmup", action="store_true",
                        help="v5: compile the step before the first request (real-time play: no stall at match start)")
    args = parser.parse_args()
    bridge = args.bridge.expanduser()
    bridge.mkdir(parents=True, exist_ok=True)
    matches_dir, instance = bridge.parent / "matches", bridge.parent.name
    model = vocab = input_vocab = None
    window, step, change_weight, inputs = 128, None, 1.0, "v2"
    fast = stepper = None
    if args.checkpoint:
        model, vocab, window, step, change_weight, inputs, input_vocab = load_model(args.checkpoint, args.threads)
        model.to(args.device)
        if inputs == "v5" and args.v5_step != "plain":
            fast = state_v5.FastStep(model).to(args.device).eval()
            stepper = torch.compile(fast.step) if args.v5_step == "compiled" else fast.step
            if args.warmup:  # as PlayerV5 does it, or the compiled step's guards recompile on the first real tick:
                for _ in range(2):  # a throwaway cache made outside inference mode, the input and step inside it
                    cache = fast.new_cache(1, args.device)
                    with torch.inference_mode():
                        stepper(torch.zeros(1, fast.size, device=args.device), cache)
                if args.device == "mps":
                    torch.mps.synchronize()
    script = None
    if args.script:
        z = np.load(args.script)
        script = dict(zip(z["t"].tolist(), z["mask"].tolist()))
    elif model is None:
        raise SystemExit("Give --checkpoint or --script")
    if args.v6_input_precision is not None and inputs != "v6":
        raise ValueError("--v6-input-precision requires a v6 checkpoint")
    if args.first_four_powers and (inputs != "v6" or not args.dump_features or args.commit != 1):
        raise ValueError("--first-four-powers requires v6, --dump-features and --commit 1")
    req_path, resp_path = bridge / "req.bin", bridge / "resp.bin"
    resp_path.write_bytes(RESP.pack(-1, 0, -1))
    resp = os.open(resp_path, os.O_WRONLY)
    req_path.write_bytes(b"")  # drop any request left over from an earlier run
    req = os.open(req_path, os.O_RDONLY)
    meta = {"checkpoint": str(args.checkpoint) if args.checkpoint else None, "step": step,
            "script": str(args.script) if args.script else None, "as_level": args.as_level, "mode": args.mode,
            "temperature": args.temperature, "seed": args.seed, "window": window, "change_weight": change_weight,
            "inputs": inputs, "device": args.device, "commit": args.commit if inputs in ("v5", "v6") else None,
            "v5_step": args.v5_step if inputs == "v5" else None}
    player, key, last_seq, last_seen = None, None, None, time.time()
    stats = {"requests": 0, "matches": 0}

    def flush():
        if player is not None and key is not None:
            stem = f"{instance}-m{key[0]:06d}-{int(key[1])}"
            player.save(matches_dir / (stem + ".policy.npz"), {**meta, "match": key[0], "instance": instance})

    def stop(*_):
        flush()
        print(json.dumps({"exit": stats}), flush=True)
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    print(json.dumps({"ready": str(bridge), **meta}), flush=True)
    while True:
        blob = os.pread(req, 4096, 0)
        request = parse(blob)
        if request is None or request["seq"] == last_seq:
            idle = time.time() - last_seen
            if args.idle_exit and idle > args.idle_exit:
                stop()
            if idle > 0.5:
                time.sleep(0.002)
            continue
        last_seq, last_seen = request["seq"], time.time()
        match_key = (request["match"], request["created_ms"])
        if match_key != key:
            flush()
            key = match_key
            seed = [args.seed, request["match"]]
            autoplay = bridge.parent / "autoplay.json"
            if autoplay.exists():
                entries = json.loads(autoplay.read_text()).get("schedule", [])
                if 0 < request["match"] <= len(entries):
                    seed = entries[request["match"] - 1].get("policy_rng_seed", seed)
            rng = np.random.default_rng(seed)
            if inputs in ("v5", "v6"):
                player = PlayerV5(model, vocab, args.as_level, args.mode, args.temperature, rng, args.lives, args.commit,
                                  dump=args.dump_features, fast=fast, stepper=stepper,
                                  input_precision=args.v6_input_precision, first_four_powers=args.first_four_powers)
            else:
                raise SystemExit(f"unsupported inputs format: {inputs!r}")
            player.sampling_seed = seed
            player.dump_world = args.dump_world
            stats["matches"] += 1
        if request["kind"] == 2:  # match over: write the sidecar now
            flush()
            player, key = None, None
            continue
        mask = player.step(request)
        os.pwrite(resp, RESP.pack(request["seq"], mask, request["seq"]), 0)
        stats["requests"] += 1


if __name__ == "__main__":
    main()
