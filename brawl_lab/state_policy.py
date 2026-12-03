"""Behaviour cloning from recorded game state: predict a fighter's next input from recent ticks.

Input data: per-match .npz files from brawl_lab.state_dataset (t_ms, fields, state[T, P, F]).
Every fighter in every match is a training example (bot-vs-bot data). Matches are split whole.
For each tick t the model sees the last WINDOW ticks of both fighters (own fighter first) and
predicts the input mask held at tick t + 1, as one choice from the training set's most common
masks plus "other". The transformer is causal, so training scores that prediction at every
position of the window; evaluation scores the last position (full context). Baselines on the same
held-out windows: repeat the current input, and always predict the most common input.

Runs on CPU, Apple MPS or CUDA; cloud/modal_state_policy.py runs it on a Modal GPU.
Usage: python -m brawl_lab.state_policy --train A.npz B.npz --val C.npz --out runs/NEW
       python -m brawl_lab.state_policy --manifest data/state/manifest.json --out runs/NEW
       python -m brawl_lab.state_policy --packed data/packed/NAME --out runs/NEW   (large datasets)
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import queue
import threading
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import state_inputs

POS_SCALE, DAMAGE_SCALE = 1000.0, 100.0
LIFE_STATES = 8
INPUT_BITS = 10  # AimUp ... PickUpThrow; the four taunt bits are dropped
DIFFICULTIES = 11  # bot difficulty ids 0..10 (3 Weak ... 8 Chosen); 0 when unknown
OWN_DIFFICULTY = slice(6 + LIFE_STATES + INPUT_BITS, 6 + LIFE_STATES + INPUT_BITS + DIFFICULTIES)  # in views()
OWN_DIFFICULTY_V3 = slice(32, 43)  # brawl_lab.state_inputs: 32 per-fighter features, then our level
LEVELS = {1: "Dummy", 3: "Weak", 4: "Easy", 5: "Medium", 6: "Hard", 7: "Extreme", 8: "Chosen", 10: "Dummy"}


def load_match(path):
    z = np.load(path, allow_pickle=False)
    fields = [str(f) for f in z["fields"]]
    state = z["state"].astype(np.float32)
    meta = json.loads(str(z["report"])) if "report" in z else {}
    return fields, state, meta


def features(fields, state, difficulty=None):
    """Per-tick features for each fighter, shape [T, P, D], and the held input masks [T, P]."""
    col = {name: i for i, name in enumerate(fields)}
    s = np.nan_to_num(state, nan=0.0)
    mask = s[..., col["input_mask"]].astype(np.int64) & ((1 << INPUT_BITS) - 1)
    life = np.clip(s[..., col["life_state"]].astype(np.int64), 0, LIFE_STATES - 1)
    parts = [
        s[..., [col["x"], col["y"]]] / POS_SCALE,
        s[..., [col["vx"], col["vy"]]] / 100.0,
        s[..., [col["damage"]]] / DAMAGE_SCALE,
        s[..., [col["stocks"]]] / 3.0,
        np.eye(LIFE_STATES, dtype=np.float32)[life],
        ((mask[..., None] >> np.arange(INPUT_BITS)) & 1).astype(np.float32),
        np.broadcast_to(np.eye(DIFFICULTIES, dtype=np.float32)[np.clip(np.array(difficulty or [0] * s.shape[1]), 0,
                        DIFFICULTIES - 1)], s.shape[:2] + (DIFFICULTIES,)),
    ]
    return np.concatenate(parts, axis=-1).astype(np.float32), mask


def views(feat, mask):
    """One sequence per fighter: own features, opponent features, and their difference."""
    out = []
    for p in range(feat.shape[1]):
        q = 1 - p if feat.shape[1] == 2 else (p + 1) % feat.shape[1]
        rel = feat[:, p, :4] - feat[:, q, :4]
        out.append((np.concatenate([feat[:, p], feat[:, q], rel], axis=-1), mask[:, p]))
    return out


class Windows:
    def __init__(self, paths, window, vocab=None, vocab_size=32):
        self.seqs = []
        for path in paths:
            fields, state, meta = load_match(path)
            order = sorted(meta.get("entities", {}), key=int)
            difficulty = [int(meta.get("difficulty", {}).get(k) or 0) for k in order] or None
            if difficulty is not None and len(difficulty) != state.shape[1]:
                difficulty = None
            self.seqs.extend(views(*features(fields, state, difficulty)))
        if vocab is None:
            counts = collections.Counter(np.concatenate([m for _, m in self.seqs]).tolist())
            vocab = [m for m, _ in counts.most_common(vocab_size)]
        self.vocab = vocab
        lookup = np.full(1 << INPUT_BITS, len(vocab), dtype=np.int64)
        lookup[np.array(vocab, dtype=np.int64)] = np.arange(len(vocab))
        self.window = window
        self.targets = [lookup[m] for _, m in self.seqs]
        self.index = np.concatenate([np.stack([np.full(len(m) - window, k), np.arange(window - 1, len(m) - 1)], 1)
                                     for k, (_, m) in enumerate(self.seqs) if len(m) > window]).astype(np.int64)
        self.dim = self.seqs[0][0].shape[1]

    def sample(self, rng, n):
        return self.index[rng.integers(0, len(self.index), n)]

    def batch(self, rows, device):
        """Window [B, W, D], next inputs [B, W] for every position, and current inputs [B, W]."""
        x = np.stack([self.seqs[k][0][t - self.window + 1:t + 1] for k, t in rows])
        y = np.stack([self.targets[k][t - self.window + 2:t + 2] for k, t in rows])
        current = np.stack([self.targets[k][t - self.window + 1:t + 1] for k, t in rows])
        return (torch.from_numpy(x).to(device), None, torch.from_numpy(y).to(device),
                torch.from_numpy(current).to(device))


class PackedWindows:
    """Windows read from brawl_lab.state_pack output (memory-mapped, never fully loaded)."""

    def __init__(self, directory, window, vocab=None, vocab_size=32, vocab_sample=5_000_000, hours=None):
        directory = Path(directory)
        meta = json.loads((directory / "sequences.json").read_text())
        self.features = np.load(directory / "features.npy", mmap_mode="r")
        self.masks = np.load(directory / "masks.npy", mmap_mode="r")
        self.files = {"features": os.open(directory / "features.npy", os.O_RDONLY),
                      "masks": os.open(directory / "masks.npy", os.O_RDONLY)}
        self.ids = None
        if (directory / "ids.npy").exists():  # inputs v3: legend, stage and move ids for embeddings
            self.ids = np.load(directory / "ids.npy", mmap_mode="r")
            self.files["ids"] = os.open(directory / "ids.npy", os.O_RDONLY)
        self.inputs = meta.get("inputs", "v2")
        self.input_vocab, self.id_sizes = meta.get("vocab"), meta.get("id_sizes")
        self.window, self.dim = window, meta["dim"]
        seqs = [s for s in meta["sequences"] if s["length"] > window]
        ticks = {s["file"]: s["length"] for s in seqs}
        if hours is not None:  # whole matches in a fixed hash order, so smaller subsets nest inside larger ones
            keep, kept = set(), 0
            for f in sorted(ticks, key=lambda f: hashlib.sha1(Path(f).name.encode()).hexdigest()):
                if kept * 16 / 3.6e6 >= hours:
                    break
                keep.add(f)
                kept += ticks[f]
            seqs = [s for s in seqs if s["file"] in keep]
        self.matches = len({s["file"] for s in seqs})
        self.hours = sum(ticks[f] for f in {s["file"] for s in seqs}) * 16 / 3.6e6
        self.offsets = np.array([s["offset"] for s in seqs], dtype=np.int64)
        self.lengths = np.array([s["length"] for s in seqs], dtype=np.int64)
        self.cum = np.cumsum([s["length"] - window for s in seqs]).astype(np.int64)
        self.total = int(self.cum[-1])
        if vocab is None:
            counts = np.bincount(np.asarray(self.masks[::max(1, len(self.masks) // vocab_sample)]),
                                 minlength=1 << INPUT_BITS)
            vocab = [int(m) for m in np.argsort(-counts)[:vocab_size] if counts[m] > 0]
        self.vocab = vocab
        self.lookup = np.full(1 << INPUT_BITS, len(vocab), dtype=np.int64)
        self.lookup[np.array(vocab, dtype=np.int64)] = np.arange(len(vocab))
        self.index = None

    def read(self, k):
        """Sequence k as (features float16 [n, D], ids int16 [n, 5] or None, class targets [n]), with one plain
        read per array. Page faults on the memory map read only about 100 MB/s; large preads run at full disk speed."""
        start, n = int(self.offsets[k]), int(self.lengths[k])
        feats = np.frombuffer(os.pread(self.files["features"], n * self.dim * 2,
                                       self.features.offset + start * self.dim * 2), np.float16).reshape(n, self.dim)
        masks = np.frombuffer(os.pread(self.files["masks"], n * 2, self.masks.offset + start * 2), np.uint16)
        ids = None
        if self.ids is not None:
            width = self.ids.shape[1]
            ids = np.frombuffer(os.pread(self.files["ids"], n * width * 2, self.ids.offset + start * width * 2),
                                np.int16).reshape(n, width)
        return feats, ids, self.lookup[masks]

    def rows(self, flat):
        k = np.searchsorted(self.cum, flat, side="right")
        t = flat - np.where(k > 0, self.cum[k - 1], 0) + self.window - 1
        return np.stack([k, t], 1)

    def sample(self, rng, n):
        return self.rows(rng.integers(0, self.total, n))

    def batch(self, rows, device):
        """Window [B, W, D], next inputs [B, W] for every position, and current inputs [B, W]."""
        end = self.offsets[rows[:, 0]] + rows[:, 1]
        span = (end - self.window + 1)[:, None] + np.arange(self.window)
        x = np.asarray(self.features[span], dtype=np.float32)
        ids = None if self.ids is None else torch.from_numpy(np.asarray(self.ids[span], dtype=np.int64)).to(device)
        y = self.lookup[np.asarray(self.masks[span + 1])]
        current = self.lookup[np.asarray(self.masks[span])]
        return (torch.from_numpy(x).to(device), ids, torch.from_numpy(y).to(device),
                torch.from_numpy(current).to(device))


class Pool:
    """Training windows from whole sequences held in memory, swapping a few for new ones every batch.

    Random windows read straight from the memory-mapped file become disk-bound once it is larger than
    RAM; whole sequences are sequential reads. Sequences enter the pool with probability proportional
    to their number of windows, so every window is equally likely in expectation.
    """

    def __init__(self, data, rng, size=512, refresh=8):
        self.data, self.rng = data, rng
        windows = data.lengths - data.window
        self.p = windows / windows.sum()
        if len(windows) <= size:  # everything fits: keep it all and weight by length
            self.slots = [self.data.read(k) for k in range(len(windows))]
            self.weights, self.refresh = self.p, 0
        else:
            self.slots = [self.data.read(k) for k in rng.choice(len(windows), size, p=self.p)]
            self.weights, self.refresh = None, refresh

    def batch(self, batch_size):
        for _ in range(self.refresh):
            self.slots[self.rng.integers(len(self.slots))] = self.data.read(self.rng.choice(len(self.p), p=self.p))
        w = self.data.window
        x, ids, y, current = [], [], [], []
        for k in self.rng.choice(len(self.slots), batch_size, p=self.weights):
            feats, idk, masks = self.slots[k]
            t = self.rng.integers(w - 1, len(masks) - 1)  # window ends at t; the target at t + 1 exists
            x.append(feats[t - w + 1:t + 1])
            if idk is not None:
                ids.append(idk[t - w + 1:t + 1])
            y.append(masks[t - w + 2:t + 2])
            current.append(masks[t - w + 1:t + 1])
        return (torch.from_numpy(np.stack(x).astype(np.float32)),
                torch.from_numpy(np.stack(ids).astype(np.int64)) if ids else None,
                torch.from_numpy(np.stack(y)), torch.from_numpy(np.stack(current)))


def _npz_views(job):
    """Worker: inputs v3/v4 for one converted match, as compact arrays (runs in a separate process)."""
    path, inputs, input_vocab = job
    with np.load(path, allow_pickle=False) as z:
        return [(x.astype(np.float16), i, m.astype(np.int16)) for x, i, m in state_inputs.from_npz(z, input_vocab, inputs)]


class GpuWindows:
    """A whole packed split held in GPU memory; windows are gathered on the GPU, so loading never limits a fast GPU.

    About 34 GB for the full v3 training split, so it suits 80 GB cards. Same selection (hours) and vocabulary as
    PackedWindows; sample() draws every window with equal probability."""

    def __init__(self, directory, window, device, vocab=None, hours=None):
        base = PackedWindows(directory, window, vocab=vocab, hours=hours)
        self.window, self.dim, self.vocab, self.device = window, base.dim, base.vocab, device
        self.inputs, self.input_vocab, self.id_sizes = base.inputs, base.input_vocab, base.id_sizes
        self.hours, self.matches, self.total = base.hours, base.matches, base.total
        n = int(base.lengths.sum())
        self.features = torch.empty((n, base.dim), dtype=torch.float16, device=device)
        self.ids = None if base.ids is None else torch.empty((n, base.ids.shape[1]), dtype=torch.int16, device=device)
        self.targets = torch.empty(n, dtype=torch.uint8, device=device)
        starts, position = [], 0
        for k in range(len(base.offsets)):
            feats, ids, targets = base.read(k)
            m = len(targets)
            self.features[position:position + m] = torch.from_numpy(feats.copy()).to(device)
            if self.ids is not None:
                self.ids[position:position + m] = torch.from_numpy(ids.copy()).to(device)
            self.targets[position:position + m] = torch.from_numpy(targets.astype(np.uint8)).to(device)
            starts.append(position)
            position += m
        self.starts = torch.tensor(starts, dtype=torch.int64, device=device)
        self.cum = torch.from_numpy(base.cum).to(device)
        self.span = torch.arange(window, device=device)
        self.index = None

    @classmethod
    def from_npz(cls, files, window, device, inputs, input_vocab, vocab=None, vocab_size=32, workers=8, ticks=None):
        """Build the split straight from converted matches (no packed file): inputs are computed by `workers`
        processes and copied into GPU memory as they arrive. vocab: the action classes; None = the split's most
        common masks."""
        import multiprocessing
        self = cls.__new__(cls)
        lengths = []
        for f in files:  # ticks per match from the manifest when given (two fighters each), else from the files
            if ticks and Path(f).name in ticks:
                lengths += [ticks[Path(f).name]] * 2
                continue
            with np.load(f, allow_pickle=False) as z:
                lengths += [len(z["t_ms"])] * z["state"].shape[1]
        n = sum(lengths)
        self.window, self.device, self.inputs, self.input_vocab = window, device, inputs, input_vocab
        self.id_sizes = state_inputs.id_sizes(input_vocab)
        self.features = self.ids = None
        masks = torch.empty(n, dtype=torch.int16, device=device)
        starts, seq_lengths, position = [], [], 0
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            for seqs in pool.imap(_npz_views, [(f, inputs, input_vocab) for f in files], chunksize=4):
                for x, i, m in seqs:
                    if self.features is None:
                        self.dim = x.shape[1]
                        self.features = torch.empty((n, self.dim), dtype=torch.float16, device=device)
                        self.ids = torch.empty((n, i.shape[1]), dtype=torch.int16, device=device)
                    k = len(m)
                    self.features[position:position + k] = torch.from_numpy(x).to(device)
                    self.ids[position:position + k] = torch.from_numpy(i).to(device)
                    masks[position:position + k] = torch.from_numpy(m).to(device)
                    starts.append(position)
                    seq_lengths.append(k)
                    position += k
        if vocab is None:
            counts = torch.bincount(masks.long(), minlength=1 << INPUT_BITS).cpu().numpy()
            vocab = [int(m) for m in np.argsort(-counts)[:vocab_size] if counts[m] > 0]
        self.vocab = vocab
        lookup = torch.full((1 << INPUT_BITS,), len(vocab), dtype=torch.uint8, device=device)
        lookup[torch.tensor(vocab, device=device)] = torch.arange(len(vocab), dtype=torch.uint8, device=device)
        self.targets = lookup[masks.long()]
        del masks
        keep = [j for j, k in enumerate(seq_lengths) if k > window]
        self.starts = torch.tensor([starts[j] for j in keep], dtype=torch.int64, device=device)
        cum = np.cumsum([seq_lengths[j] - window for j in keep]).astype(np.int64)
        self.cum = torch.from_numpy(cum).to(device)
        self.total = int(cum[-1])
        self.matches = len(files)
        self.hours = n / 2 * 16 / 3.6e6
        self.span = torch.arange(window, device=device)
        self.index = None
        return self

    def rows(self, flat):
        flat = torch.as_tensor(flat, device=self.device)
        k = torch.searchsorted(self.cum, flat, right=True)
        t = flat - torch.where(k > 0, self.cum[(k - 1).clamp(min=0)], torch.zeros_like(flat)) + self.window - 1
        return torch.stack([k, t], 1)

    def sample(self, rng, n):
        return self.rows(torch.randint(0, self.total, (n,), device=self.device))

    def batch(self, rows, device=None):
        rows = torch.as_tensor(rows, device=self.device)
        span = (self.starts[rows[:, 0]] + rows[:, 1] - self.window + 1)[:, None] + self.span
        ids = None if self.ids is None else self.ids[span].long()
        return self.features[span].float(), ids, self.targets[span + 1].long(), self.targets[span].long()


class Prefetch:
    """Builds training batches on a background thread while the GPU runs the previous step."""

    def __init__(self, make_batch, depth=4):
        self.queue = queue.Queue(depth)

        def work():
            while True:
                self.queue.put(make_batch())

        threading.Thread(target=work, daemon=True).start()

    def next(self, device):
        return tuple(None if t is None else t.to(device, non_blocking=True) for t in self.queue.get())


class Block(nn.Module):
    def __init__(self, width, heads, dropout=0.1):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        b, t, w = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        a = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True,
                                                       dropout_p=self.dropout if self.training else 0.0)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(b, t, w)))
        return x + self.drop(self.mlp(self.norm2(x)))


class Policy(nn.Module):
    """Causal transformer: logits for the next input at every position of the window, [B, W, classes]."""

    def __init__(self, dim, classes, width=256, layers=4, heads=4, window=128, id_sizes=None):
        super().__init__()
        self.inp = nn.Linear(dim, width)
        self.pos = nn.Parameter(torch.zeros(1, window, width))
        # inputs v3: one learned embedding per id column (legends, stage, moves), added to the projected input
        self.embeds = nn.ModuleList([nn.Embedding(n, width) for n in (id_sizes or [])])
        self.blocks = nn.Sequential(*[Block(width, heads) for _ in range(layers)])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, classes))

    def forward(self, x, ids=None):
        h = self.inp(x) + self.pos[:, -x.shape[1]:]
        for k, embed in enumerate(self.embeds):
            h = h + embed(ids[..., k])
        return self.head(self.blocks(h))


def calibrate(logits, current, change_weight):
    """Undo training with change ticks weighted by change_weight, so probabilities are calibrated again.

    Weighting the loss makes the model's optimum q(y) proportional to w(y) p(y); dividing the
    non-current classes by w recovers p."""
    if change_weight == 1:
        return logits
    shift = torch.full_like(logits, -math.log(change_weight))
    return logits + shift.scatter(-1, current[..., None], 0.0)


def evaluate(model, data, device, batch_size, amp=None, change_weight=1.0):
    """Held-out scores at the last position of each window (full context).

    The loss splits exactly into timing (keep holding vs change, loss_timing) and choice (which new
    input given a change, loss_choice). change_accuracy: right new input on the exact tick it changes.
    change_recall / change_precision: whether a change was predicted at all. change_choice_accuracy:
    given a change, the best non-current class is right. change_early_2: the right new input was the
    top guess on the change tick or up to 2 ticks before it."""
    model.eval()
    total = collections.Counter()
    by_level = collections.defaultdict(collections.Counter)
    with torch.no_grad():
        for i in range(0, len(data.index), batch_size):
            x, ids, y_all, current_all = data.batch(data.index[i:i + batch_size], device)
            with torch.autocast(device.split(":")[0], dtype=amp, enabled=amp is not None):
                logits_all = model(x, ids)
            logits_all = calibrate(logits_all.float(), current_all, change_weight)
            loss_all = nn.functional.cross_entropy(logits_all.flatten(0, 1), y_all.flatten(), reduction="sum")
            logp = logits_all[:, -1].log_softmax(-1)
            y, current = y_all[:, -1], current_all[:, -1]
            nll = -logp.gather(1, y[:, None])[:, 0]
            p_stay = logp.gather(1, current[:, None])[:, 0].exp().clamp(1e-6, 1 - 1e-6)
            changed = y != current
            timing = torch.where(changed, -torch.log1p(-p_stay), -torch.log(p_stay))
            pred = logp.argmax(-1)
            pred_changed = pred != current
            choice = logp.scatter(1, current[:, None], -math.inf).argmax(-1)
            early = (logits_all[:, -3:].argmax(-1) == y[:, None]).any(1)
            stats = {"n": torch.ones_like(nll), "nll": nll, "timing": timing, "correct": pred == y,
                     "repeat": ~changed, "changed": changed, "change_correct": (pred == y) & changed,
                     "pred_changed": pred_changed, "both_changed": pred_changed & changed,
                     "choice_correct": (choice == y) & changed, "early": early & changed}
            version = getattr(data, "inputs", "v2")
            level = x[:, -1, OWN_DIFFICULTY if version == "v2" else state_inputs.level_slice(version)].argmax(-1)
            total["loss_all"] += loss_all.item()
            for k, v in stats.items():
                total[k] += v.float().sum().item()
            for lv in level.unique().tolist():
                pick = level == lv
                for k in ("n", "correct", "changed", "change_correct"):
                    by_level[LEVELS.get(lv, str(lv))][k] += stats[k][pick].float().sum().item()
    model.train()
    n, changes = total["n"], max(total["changed"], 1)
    return {"loss": total["nll"] / n, "loss_all_positions": total["loss_all"] / (n * data.window),
            "loss_timing": total["timing"] / n, "loss_choice": (total["nll"] - total["timing"]) / n,
            "accuracy": total["correct"] / n, "baseline_repeat_accuracy": total["repeat"] / n,
            "changed_share": total["changed"] / n, "change_accuracy": total["change_correct"] / changes,
            "change_recall": total["both_changed"] / changes,
            "change_precision": total["both_changed"] / max(total["pred_changed"], 1),
            "change_choice_accuracy": total["choice_correct"] / changes, "change_early_2": total["early"] / changes,
            "by_level": {lv: {"accuracy": c["correct"] / c["n"], "change_accuracy": c["change_correct"] / max(c["changed"], 1)}
                         for lv, c in sorted(by_level.items())},
            "windows": int(n)}


def flatten(metrics, prefix):
    out = {}
    for k, v in metrics.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}/{k}"))
        else:
            out[f"{prefix}/{k}"] = v
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", nargs="+")
    parser.add_argument("--val", nargs="+")
    parser.add_argument("--manifest", type=Path, help="Use the train/val files listed by brawl_lab.state_manifest")
    parser.add_argument("--packed", type=Path, help="Directory from brawl_lab.state_pack (train/ and val/)")
    parser.add_argument("--train-hours", type=float, help="With --packed: train on only this many hours of matches")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--amp", choices=["bf16", "none"], default="bf16", help="Autocast precision on MPS/CUDA")
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else
                        ("cuda" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-windows", type=int, default=50000, help="Fixed random subset of held-out windows")
    parser.add_argument("--change-weight", type=float, default=1.0,
                        help="Loss weight for ticks where the input changes (evaluation undoes the bias)")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--wandb-project", help="Log curves to this Weights & Biases project")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-group")
    parser.add_argument("--run-name", help="W&B run name (default: the --out folder name)")
    parser.add_argument("--ckpt-every", type=int, default=0, help="Save ckpt-NNNNNN.pt this often (default: every eval)")
    parser.add_argument("--heads", type=int, default=0, help="Attention heads (default: max(4, width / 64))")
    parser.add_argument("--gpu-data", action="store_true", help="With --packed: hold the splits in GPU memory")
    parser.add_argument("--npz-manifest", type=Path, help="Build v3/v4 inputs from these matches straight into GPU memory")
    parser.add_argument("--npz-root", type=Path, help="Directory holding the manifest's .npz files (by file name)")
    parser.add_argument("--inputs", choices=["v3", "v4"], default="v4", help="With --npz-manifest")
    parser.add_argument("--workers", type=int, default=8, help="With --npz-manifest: processes computing inputs")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if args.manifest:
        files = json.loads(args.manifest.read_text())["summary"]["files"]
        args.train, args.val = files["train"], files["val"]
    if args.npz_manifest:
        from .state_pack import build_vocab
        manifest = json.loads(args.npz_manifest.read_text())
        summary = manifest["summary"]
        ticks = {Path(m["file"]).name: m["ticks"] for m in manifest.get("matches", [])}
        files = {s: [str(args.npz_root / Path(f).name) if args.npz_root else f for f in fs]
                 for s, fs in summary["files"].items()}
        input_vocab = summary.get("vocab") or build_vocab(files["train"] + files["val"] + files.get("test", []))
        started_loading = time.time()
        train = GpuWindows.from_npz(files["train"], args.window, args.device, args.inputs, input_vocab, workers=args.workers,
                                    ticks=ticks)
        val = GpuWindows.from_npz(files["val"], args.window, args.device, args.inputs, input_vocab, vocab=train.vocab,
                                  workers=args.workers, ticks=ticks)
        val.index = val.rows(np.sort(rng.choice(val.total, min(args.val_windows, val.total), replace=False)))
        print(json.dumps({"loaded_seconds": round(time.time() - started_loading, 1), "train_rows": len(train.targets),
                          "gpu_gb": round(torch.cuda.memory_allocated() / 1e9, 1) if args.device.startswith("cuda") else None}),
              flush=True)
    elif args.packed and args.gpu_data:
        vocab = PackedWindows(args.packed / "train", args.window).vocab  # same classes for every subset size
        train = GpuWindows(args.packed / "train", args.window, args.device, vocab=vocab, hours=args.train_hours)
        val = GpuWindows(args.packed / "val", args.window, args.device, vocab=vocab)
        val.index = val.rows(np.sort(rng.choice(val.total, min(args.val_windows, val.total), replace=False)))
    elif args.packed:
        train = PackedWindows(args.packed / "train", args.window)
        if args.train_hours is not None:  # same classes for every subset size
            train = PackedWindows(args.packed / "train", args.window, vocab=train.vocab, hours=args.train_hours)
        vocab = train.vocab
        val = PackedWindows(args.packed / "val", args.window, vocab=vocab)
        val.index = val.rows(np.sort(rng.choice(val.total, min(args.val_windows, val.total), replace=False)))
    else:
        if not args.train or not args.val:
            raise SystemExit("Give --train and --val files, --manifest, or --packed")
        train = Windows(args.train, args.window)
        val = Windows(args.val, args.window, vocab=train.vocab)
        if len(val.index) > args.val_windows:
            val.index = val.index[rng.choice(len(val.index), args.val_windows, replace=False)]
    classes = len(train.vocab) + 1
    heads = args.heads or max(4, args.width // 64)
    id_sizes = getattr(train, "id_sizes", None)
    model = Policy(train.dim, classes, args.width, args.layers, heads, window=args.window, id_sizes=id_sizes).to(args.device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    # linear warmup, then cosine decay to 10% of the peak rate
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lambda i: min(1.0, (i + 1) / args.warmup) * (
        0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, i / args.steps)))))
    amp = torch.bfloat16 if args.amp == "bf16" and args.device.split(":")[0] in ("mps", "cuda") else None
    train_windows = train.total if isinstance(train, (PackedWindows, GpuWindows)) else len(train.index)
    print(json.dumps({"train_windows": train_windows, "train_hours": round(getattr(train, "hours", 0), 2),
                      "train_matches": getattr(train, "matches", None), "val_windows": len(val.index), "classes": classes,
                      "params": sum(p.numel() for p in model.parameters()), "device": args.device}), flush=True)
    saved_args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    saved_args.update(heads=heads, inputs=getattr(train, "inputs", "v2"))
    extra = {"id_sizes": id_sizes, "inputs": getattr(train, "inputs", "v2"), "input_vocab": getattr(train, "input_vocab", None)}
    run = None
    if args.wandb_project:
        import wandb  # only metrics and config are sent; checkpoints and data stay local
        run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, group=args.wandb_group,
                         name=args.run_name or args.out.name, dir=str(args.out), settings=wandb.Settings(console="off"),
                         config={**saved_args, "train_windows": train_windows, "train_hours": getattr(train, "hours", None),
                                 "train_matches": getattr(train, "matches", None), "classes": classes,
                                 "params": sum(p.numel() for p in model.parameters())})
    history, best, start = [], None, time.time()
    seen, loss_sum, tick = 0, torch.zeros((), device=args.device), time.time()
    if isinstance(train, GpuWindows):
        class OnDevice:  # batches are gathered on the GPU itself
            def next(self, device):
                return train.batch(train.sample(None, args.batch_size))
        batches = OnDevice()
    elif isinstance(train, PackedWindows):
        pool = Pool(train, rng)
        batches = Prefetch(lambda: pool.batch(args.batch_size))
    else:
        batches = Prefetch(lambda: train.batch(train.sample(rng, args.batch_size), "cpu"))
    for step in range(1, args.steps + 1):
        x, ids, y, current = batches.next(args.device)
        with torch.autocast(args.device.split(":")[0], dtype=amp, enabled=amp is not None):
            logits = model(x, ids)
        per_tick = nn.functional.cross_entropy(logits.float().flatten(0, 1), y.flatten(), reduction="none")
        if args.change_weight != 1:
            weight = 1 + (args.change_weight - 1) * (y.flatten() != current.flatten()).float()
            loss = (per_tick * weight).sum() / weight.sum()
        else:
            loss = per_tick.mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        sched.step()
        seen += y.numel()
        loss_sum += loss.detach()
        if step % args.log_every == 0:
            now = time.time()
            train_log = {"train/loss": loss_sum.item() / args.log_every, "train/lr": sched.get_last_lr()[0],
                         "train/steps_per_second": args.log_every / (now - tick), "train/targets_seen": seen,
                         "train/epochs": seen / max(train_windows, 1)}
            loss_sum.zero_()
            tick = now
            if run:
                run.log(train_log, step=step)
        if step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate(model, val, args.device, 1024, amp=amp, change_weight=args.change_weight)
            metrics.update(step=step, train_loss=loss.item(), lr=sched.get_last_lr()[0],
                           seconds=round(time.time() - start, 1))
            history.append(metrics)
            print(json.dumps(metrics), flush=True)
            checkpoint = {"model": model.state_dict(), "vocab": train.vocab, "args": saved_args, "step": step, **extra}
            if step % (args.ckpt_every or args.eval_every) == 0 or step == args.steps:
                torch.save(checkpoint, args.out / f"ckpt-{step:06d}.pt")
            if best is None or metrics["loss"] < best["loss"]:
                best = metrics
                torch.save(checkpoint, args.out / "policy-best.pt")
            if run:
                run.log(flatten({k: v for k, v in metrics.items() if k not in ("step", "train_loss", "lr", "seconds")},
                                "val"), step=step)
                run.summary.update(flatten({k: v for k, v in best.items() if k != "by_level"}, "best"))
    torch.save({"model": model.state_dict(), "vocab": train.vocab, "args": saved_args, "step": args.steps, **extra},
               args.out / "policy.pt")
    (args.out / "metrics.json").write_text(json.dumps({"history": history, "best": best, "args": saved_args,
                                                       "train_hours": getattr(train, "hours", None),
                                                       "train_matches": getattr(train, "matches", None),
                                                       "vocab": train.vocab}, indent=1))
    if run:
        run.finish()


if __name__ == "__main__":
    main()
