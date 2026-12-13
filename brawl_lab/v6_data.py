"""Deterministic indexed batches shared by both v6 experiment arms and resume."""
import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from . import state_v6 as v6

REPO = Path(__file__).resolve().parents[1]


def load_index(directory, split, limit=None):
    """Matches of one split from shard indexes: dicts with path, name, offset, size, ticks."""
    directory = Path(directory)
    names = sorted(p.stem for p in directory.glob(f"{split}-*.json"))
    names = [n for n in names if (directory / f"{n}.tar").exists()]
    if limit:
        names = names[:limit]
    entries = []
    for n in names:
        index = json.loads((directory / f"{n}.json").read_text())
        for name, m in index["matches"].items():
            entries.append({"path": str(directory / f"{n}.tar"), "name": name, "offset": m["offset"], "size": m["size"],
                            "ticks": m["ticks"]})
    return entries, names


def load_manifest(path, split):
    """Matches of one split from a manifest JSON, read from local .npz files."""
    path = Path(path)
    entries = []
    for m in json.loads(path.read_text())["matches"]:
        if m.get("split") != split:
            continue
        f = Path(m["file"])
        f = f if f.is_absolute() else (path.parent / f if (path.parent / f).exists() else REPO / f)
        entries.append({"path": str(f), "name": f.name, "offset": 0, "size": f.stat().st_size, "ticks": m["ticks"]})
    return entries


def labelled_view(rec):
    """The fighter with explicit expert labels in a recording, else None."""
    if "expert" not in rec:
        return None
    has = (rec["expert"] >= 0).any(0)
    return int(np.argmax(has)) if has.any() else None


def apply_contract(entries, contract, split):
    """Join a frozen match/perspective allowlist to local or cloud shard entries."""
    wanted = {e["name"]: e for e in contract["matches"] if e["split"] == split}
    found = {}
    for entry in entries:
        if entry["name"] not in wanted:
            continue
        spec = wanted[entry["name"]]
        if entry["name"] in found or entry["ticks"] != spec["ticks"] or entry["size"] != spec["size"]:
            raise ValueError("contract duplicate or recording dimensions changed")
        if not spec["views"] or any(v not in (0, 1) for v in spec["views"]):
            raise ValueError("invalid expert perspectives")
        found[entry["name"]] = {**entry, "views": spec["views"], "sha256": spec["sha256"], "seed": spec["seed"]}
    if set(found) != set(wanted):
        raise ValueError(f"contract recordings missing from {split}: {len(set(wanted) - set(found))}")
    return [found[name] for name in sorted(found)]


def checked_record(reader, entry, vocab, assets):
    raw = reader.read(entry)
    if "sha256" in entry and hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise ValueError(f"recording bytes changed: {entry['name']}")
    rec = v6.record_from_npz(raw, vocab, assets)
    if "views" in entry:
        if rec.get("game_seed") != entry["seed"] or any(rec["levels"][v] != 8 for v in entry["views"]):
            raise ValueError("contract seed/expert perspective does not match recording")
    return rec


class Reader:
    """Bounded descriptor cache for both tar shards and local recordings."""
    def __init__(self):
        self.fds = OrderedDict()

    def read(self, entry):
        path = entry["path"]
        if path not in self.fds:
            self.fds[path] = os.open(path, os.O_RDONLY)
            if len(self.fds) > 64:
                os.close(self.fds.popitem(last=False)[1])
        self.fds.move_to_end(path)
        value = os.pread(self.fds[path], entry["size"], entry["offset"])
        if len(value) != entry["size"]:
            raise OSError(f"short recording read: {entry['name']}")
        return value

    def __del__(self):
        for fd in self.fds.values():
            os.close(fd)


def make_chunk(rec, start, span, view):
    c = v6.chunk_of(rec, start, span, view)
    c["start"] = start
    target = rec.get("expert", rec["mask"])[start:start + span, view]
    c["target"] = np.maximum(target, 0).astype(np.int16)
    c["valid"] = (target >= 0) & (rec["ff"][start:start + span, view, 0] > 0)
    c["outcome"] = rec["outcome"][start:start + span, view] if "outcome" in rec else np.full(span, -1, np.int16)
    return c


def stack(chunks):
    b = v6.batch_tensors(chunks)
    for k in ("start", "target", "valid", "outcome"):
        b[k] = torch.from_numpy(np.stack([c[k] for c in chunks]))
    return b


def split(batch, seq, chunk, burn, device):
    b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    inputs = {k: b[k][:, :seq] for k in v6.PER_TICK}
    inputs["static"] = b["static"]
    targets = torch.stack([b["target"][:, 1 + k:1 + k + seq] for k in range(chunk)], -1).long()
    valid = torch.stack([b["valid"][:, 1 + k:1 + k + seq] for k in range(chunk)], -1)
    outcome = torch.stack([b["outcome"][:, 1 + k:1 + k + seq] for k in range(chunk)], -1)
    scored = (torch.arange(seq, device=device)[None] >= (b["start"] > 0)[:, None] * burn)
    valid = valid & scored[..., None]
    return inputs, targets, valid & (outcome < 0), outcome, scored


class Batches(torch.utils.data.Dataset):
    """Batch i depends only on seed, i and the frozen data description, not worker timing.

    Every block of 64 batches selects a length-weighted pool. The cache only avoids
    rereads; it never changes sampling. A resumed run starts directly at the next i.
    """
    def __init__(self, entries, vocab, assets, seq, chunk, batch_size, steps, seed=0, extra=(), extra_frac=.25,
                 pool=32, start=0, excluded_seeds=()):
        self.groups = [list(entries), list(extra)]
        self.vocab, self.assets = vocab, assets
        self.seq, self.chunk, self.batch_size, self.steps, self.seed = seq, chunk, batch_size, steps, seed
        self.pool, self.start = pool, start
        self.excluded_seeds = set(excluded_seeds)
        self.extra_n = round(batch_size * extra_frac) if extra else 0
        if not 0 <= self.extra_n <= batch_size or not pool > 0:
            raise ValueError("invalid mixture/pool")
        self.weights = []
        for group, count in zip(self.groups, [batch_size - self.extra_n, self.extra_n]):
            w = np.array([max(0, e["ticks"] - seq - chunk + 1) * len(e.get("views", [0, 1])) for e in group], np.float64)
            if count and (not len(w) or w.sum() == 0):
                raise ValueError("no sufficiently long matches in a required data source")
            self.weights.append(w / w.sum() if w.sum() else w)
        self.cache = OrderedDict()
        self.reader = None

    def __len__(self):
        return self.steps - self.start

    def record(self, group, index):
        key = (group, index)
        if key not in self.cache:
            if self.reader is None:
                self.reader = Reader()
            self.cache[key] = checked_record(self.reader, self.groups[group][index], self.vocab, self.assets)
            if len(self.cache) > 2 * self.pool:
                self.cache.popitem(last=False)
        if self.cache[key].get("game_seed") in self.excluded_seeds:
            raise ValueError("reserved final-evaluation game seed found in training data")
        self.cache.move_to_end(key)
        return self.cache[key]

    def selection(self, step):
        rng = np.random.default_rng([self.seed, step, 1])
        selected = []
        span = self.seq + self.chunk
        for g, count in enumerate([self.batch_size - self.extra_n, self.extra_n]):
            if not count:
                continue
            prng = np.random.default_rng([self.seed, step // 64, g, 2])
            pool = prng.choice(len(self.groups[g]), self.pool, p=self.weights[g])
            for idx in rng.choice(pool, count):
                e = self.groups[g][idx]
                start = int(rng.integers(e["ticks"] - span + 1))
                views = e.get("views", [0, 1])
                selected.append((g, int(idx), start, int(views[int(rng.integers(len(views)))])))
        return selected

    def __getitem__(self, index):
        chunks = []
        for g, idx, start, view in self.selection(index + self.start):
            rec = self.record(g, idx)
            labelled = labelled_view(rec)
            if "expert" in rec and labelled is None:
                raise ValueError("teacher match has no teacher labels")
            chunks.append(make_chunk(rec, start, self.seq + self.chunk, labelled if labelled is not None else view))
        return stack(chunks)


def validation(entries, vocab, assets, seq, chunk, matches=64, per_match=2, excluded_seeds=()):
    reader, chunks = Reader(), []
    chosen = sorted(entries, key=lambda e: hashlib.sha256(e["name"].encode()).hexdigest())[:matches]
    for entry in chosen:
        rec = checked_record(reader, entry, vocab, assets)
        if rec.get("game_seed") in excluded_seeds:
            raise ValueError("reserved final-evaluation game seed found in validation data")
        n = len(rec["ff"]) - seq - chunk
        if n < 0:
            continue
        labelled = labelled_view(rec)
        if "expert" in rec and labelled is None:
            raise ValueError("validation teacher match has no labels")
        for k in range(per_match):
            for view in ([labelled] if labelled is not None else entry.get("views", [0, 1])):
                chunks.append(make_chunk(rec, int(n * (k + .5) / per_match), seq + chunk, view))
    if not chunks:
        raise ValueError("empty validation set")
    return chunks


def fingerprint(entries):
    return hashlib.sha256(json.dumps([{k: e[k] for k in ("name", "offset", "size", "ticks", "views", "sha256", "seed") if k in e} for e in entries],
                                     sort_keys=True).encode()).hexdigest()
