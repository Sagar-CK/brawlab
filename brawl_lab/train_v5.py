"""Train policy v5 (brawl_lab.state_v5) on collector-3 matches stored as tar shards (brawl_lab.state_shards).

Data never has to fit in memory: each loader worker keeps a pool of whole matches (read from a shard with one pread
and turned into a compact record, about 40 ms each), cuts training chunks from them for both fighters, and swaps a
few matches for new ones every batch. Matches enter the pool in proportion to their length and leave at the rate
that makes every tick equally likely in expectation, as in brawl_lab.state_policy.Pool.

A chunk is `seq` ticks of input plus the next `chunk` held masks of the own fighter as targets for every tick. With
sliding-window attention a tick's context reaches back `window` ticks per layer, so the first `burn` ticks of a
chunk that starts mid-match are context only (no loss); chunks starting at a match's first tick are scored from
tick 0, as a live match is.

Validation: a fixed set of chunks from the val shards (the same every run with the same --val-matches), scored at
every supervised tick. Metrics as in state_policy.evaluate, for head 1 (the next tick): loss, its timing / choice
split, accuracy against the repeat baseline, change accuracy, recall and precision; plus the loss of every head and
accuracy by our own bot level.

DAgger fine-tuning: --init starts from a checkpoint's weights (its architecture and vocabulary; a fresh optimizer and
schedule), and --extra-manifest adds matches from brawl_lab.state_dagger, --extra-frac of every batch. Their chunks
are cut for the fighter with teacher labels, and its targets are the teacher's masks (the policy's own held masks
stay in the inputs); validation also scores the extra matches' val split ("extra" in the metrics). --train-manifest
reads the original matches straight from local .npz files (a state_manifest file) instead of shards.

Tick weights (tick_weights): --threat-weight counts the ticks where the opponent attacks close by more in the loss,
--change-weight the ticks where the target buttons change. Validation is unweighted either way, and also reports the
loss on those ticks (loss_threat, loss_changed). Matches with outcome labels (brawl_lab.state_outcome, the policy's own
play) are scored only at their labelled attack presses: --outcome-loss target, cross-entropy on their labels with
weight --outcome-weight; --outcome-loss attack, attack_loss (a policy-gradient step on starting an attack) times it.

Usage: python -m brawl_lab.train_v5 --shards /vol/v3 --out /vol/runs/NAME [--width 512 --layers 8 --steps 50000]
       python -m brawl_lab.train_v5 --shards /tmp/v3-shards --train-split val --out runs/v5-local --steps 20 --device mps
       python -m brawl_lab.train_v5 --train-manifest data/state/collector-v3-manifest.json --init CKPT \
           --extra-manifest data/state/dagger/manifest.json --extra-frac 0.5 --steps 3000 --lr 1e-4 --out runs/NAME
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import state_v5 as v5

REPO = Path(__file__).resolve().parents[1]
LEVELS = {0: "unknown", 1: "Dummy", 3: "Weak", 4: "Easy", 5: "Medium", 6: "Hard", 7: "Extreme", 8: "Chosen"}
THREAT_DISTANCE = 400  # game units; as analysis/defense_analysis.py's "close attacks"


def load_index(directory, split, limit=None):
    """Matches of one split from the shard indexes: dicts with path, name, offset, size, ticks (sorted shard order)."""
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
    """Matches of one split from a manifest (state_manifest, or state_dagger's), read from whole local .npz files.
    Paths are relative to the manifest's folder or, failing that, to the repository."""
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
    """The fighter with teacher labels in a DAgger match (brawl_lab.state_dagger), else None."""
    if "expert" not in rec:
        return None
    has = (rec["expert"] >= 0).any(0)
    return int(np.argmax(has)) if has.any() else None


def make_chunk(rec, start, span, view):
    """v5.chunk_of plus the targets: the fighter's own held masks, or the teacher's where the match has labels."""
    c = v5.chunk_of(rec, start, span, view)
    c["start"] = start
    target = rec["mask"][start:start + span, view]
    if "expert" in rec:
        label = rec["expert"][start:start + span, view]
        target = np.where(label >= 0, label, target)
    c["target"] = target.astype(np.int16)
    if "outcome" in rec:
        c["outcome"] = rec["outcome"][start:start + span, view]
    return c


class Reader:
    def __init__(self):
        self.fds = {}

    def read(self, entry):
        fd = self.fds.get(entry["path"])
        if fd is None:
            fd = self.fds[entry["path"]] = os.open(entry["path"], os.O_RDONLY)
        data = os.pread(fd, entry["size"], entry["offset"])
        if len(data) != entry["size"]:
            raise OSError(f"short read of {entry['name']}")
        return data


def stack(chunks, seq):
    batch = v5.batch_tensors(chunks)
    batch["start"] = torch.tensor([c["start"] for c in chunks], dtype=torch.int64)
    batch["target"] = torch.from_numpy(np.stack([c["target"] for c in chunks]))
    if any("outcome" in c for c in chunks):  # -1: a match without outcome labels (every tick counts)
        batch["outcome"] = torch.from_numpy(np.stack([c.get("outcome", np.full(len(c["target"]), -1, np.int8))
                                                      for c in chunks]))
    return batch


class Stream(torch.utils.data.IterableDataset):
    """Endless training batches (dicts of CPU tensors), built in loader workers."""

    def __init__(self, entries, vocab, seq, chunk, burn, batch_size, pool=32, seed=0, extra=None, extra_frac=0.0,
                 teacher_outcomes=False, neutral_outcomes=False):
        super().__init__()
        self.entries, self.vocab, self.seq, self.chunk, self.burn = entries, vocab, seq, chunk, burn
        self.batch_size, self.pool_size, self.seed = batch_size, pool, seed
        self.teacher_outcomes, self.neutral_outcomes = teacher_outcomes, neutral_outcomes
        self.extra = extra or []
        self.extra_n = int(round(batch_size * extra_frac)) if self.extra else 0  # chunks per batch from extra matches
        span = seq + chunk

        def weights(entries):
            ticks = np.array([e["ticks"] for e in entries], np.float64)
            p = np.clip(ticks - span, 0, None)
            return p / p.sum(), float((p / p.sum() * ticks).sum())  # matches enter in proportion to their length

        self.p, mean_ticks = weights(entries)
        self.refresh = (batch_size - self.extra_n) * (seq - burn) / (2 * mean_ticks)  # matches swapped per batch
        if self.extra_n:  # one fighter per extra match (the labelled one)
            self.xp, x_mean = weights(self.extra)
            self.xrefresh = self.extra_n * (seq - burn) / x_mean

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        worker = info.id if info else 0
        rng = np.random.default_rng([self.seed, worker, int(time.time() * 1000) % 2**31])
        reader = Reader()
        span = self.seq + self.chunk

        def load(entries=self.entries, p=self.p):
            for _ in range(5):
                e = entries[rng.choice(len(entries), p=p)]
                try:
                    rec = v5.record_from_npz(reader.read(e), self.vocab)
                except (OSError, ValueError, KeyError) as error:
                    print(json.dumps({"skip": e["name"], "error": repr(error)}), flush=True)
                    continue
                if len(rec["ff"]) > span:
                    if self.teacher_outcomes and entries is self.extra:
                        add_teacher_outcomes(rec)
                    if self.neutral_outcomes and entries is self.extra:
                        add_neutral_outcomes(rec)
                    return rec
            raise RuntimeError("could not read matches")

        pool = [load() for _ in range(self.pool_size)]
        xpool = [load(self.extra, self.xp) for _ in range(min(self.pool_size, len(self.extra)))] if self.extra_n else []
        while True:
            for _ in range(int(self.refresh) + (rng.random() < self.refresh % 1)):
                pool[rng.integers(len(pool))] = load()
            if xpool:
                for _ in range(int(self.xrefresh) + (rng.random() < self.xrefresh % 1)):
                    xpool[rng.integers(len(xpool))] = load(self.extra, self.xp)
            chunks = []
            for slot in rng.integers(len(pool), size=self.batch_size - self.extra_n):
                rec = pool[slot]
                start = int(rng.integers(0, len(rec["ff"]) - span + 1))
                chunks.append(make_chunk(rec, start, span, int(rng.integers(2))))
            for slot in rng.integers(max(len(xpool), 1), size=self.extra_n):
                rec = xpool[slot]
                view = labelled_view(rec)
                start = int(rng.integers(0, len(rec["ff"]) - span + 1))
                chunks.append(make_chunk(rec, start, span, int(rng.integers(2)) if view is None else view))
            yield stack(chunks, self.seq)


def val_chunks(entries, vocab, seq, chunk, matches, per_match, labelled=False):
    """Fixed validation chunks: the first `matches` val matches by name hash, `per_match` evenly spaced chunks per
    fighter view (only the labelled fighter's with `labelled`)."""
    chosen = sorted(entries, key=lambda e: hashlib.sha1(e["name"].encode()).hexdigest())[:matches]
    reader, chunks = Reader(), []
    for e in chosen:
        rec = v5.record_from_npz(reader.read(e), vocab)
        n = len(rec["ff"]) - (seq + chunk)
        if n <= 0:
            continue
        views = (0, 1)
        if labelled:
            views = [labelled_view(rec)] if labelled_view(rec) is not None else []
        for k in range(per_match):
            start = int(n * (k + 0.5) / per_match)
            for view in views:
                chunks.append(make_chunk(rec, start, seq + chunk, view))
    return chunks


def split_batch(batch, seq, chunk, burn, device):
    """Model inputs (first seq ticks), targets [B, seq, chunk] (own mask at t+1..t+chunk), current own mask [B, seq]
    and the loss mask [B, seq]."""
    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    inputs = {k: (v[:, :seq] if k in v5.PER_TICK else v) for k, v in batch.items()}
    own = batch["mask"][..., 0].long()
    target = batch["target"].long() if "target" in batch else own  # the teacher's masks in DAgger chunks
    targets = torch.stack([target[:, 1 + k:1 + k + seq] for k in range(chunk)], -1)
    first = (batch["start"] > 0).long() * burn
    scored = torch.arange(seq, device=device)[None] >= first[:, None]
    return inputs, targets, own[:, :seq], scored


def threat(inputs, distance=THREAT_DISTANCE):
    """Ticks [B, seq] where the opponent is in a move (an attack) within `distance` of the own fighter."""
    ff, fc = inputs["ff"].float(), inputs["fc"]
    near = torch.hypot(ff[..., 0, 1] - ff[..., 1, 1], ff[..., 0, 2] - ff[..., 1, 2]) * 1000 < distance
    return near & (fc[..., 1, 2] > 0) & (ff[..., 0, 0] > 0) & (ff[..., 1, 0] > 0)


def tick_weights(inputs, targets, current, args):
    """Loss weight per tick and head [B, seq, chunk], or None. --threat-weight: extra weight on threat ticks, a test of
    the state alone, so the best prediction at each tick stays the same and only the model's attention shifts towards
    them. --change-weight: extra weight on targets that differ from the current own mask; this one also raises the
    predicted chance of a change. Matches with outcome labels (brawl_lab.state_outcome) count only at their labelled
    attack presses, with weight --outcome-weight."""
    outcome = inputs.get("outcome")
    if not (args.threat_weight or args.change_weight or outcome is not None):
        return None
    w = torch.ones(targets.shape, device=targets.device)
    if args.threat_weight:
        w = w + args.threat_weight * threat(inputs, args.threat_distance)[..., None].float()
    if args.change_weight:
        w = w + args.change_weight * (targets != current[..., None]).float()
    if outcome is not None:  # labels sit at the target's row, as the targets do (split_batch)
        seq, chunk = targets.shape[1:]
        o = torch.stack([outcome[:, 1 + k:1 + k + seq] for k in range(chunk)], -1)
        labelled = args.outcome_weight if args.outcome_loss == "target" else 0.0  # "attack": attack_loss scores them
        teacher = (o == 3) | (o == 4)  # the teacher's presses keep their cross-entropy; 5: a policy's neutral press
        w = w * torch.where((o < 0) | teacher, 1.0, torch.where((o == 1) | (o == 2), labelled, 0.0))
    return w


HEAVY_BIT, LIGHT_BIT = 1 << 6, 1 << 7
ATTACK_BITS = HEAVY_BIT | LIGHT_BIT
_starts = {}


def attack_starts(device, bits=ATTACK_BITS):
    """[1024 held now, 1024 next] bool: the next mask presses one of `bits` not held now."""
    if (device, bits) not in _starts:
        m = torch.arange(v5.MASKS, device=device)
        _starts[device, bits] = (m[None, :] & ~m[:, None] & bits) != 0
    return _starts[device, bits]


def add_teacher_outcomes(rec):
    """Outcome labels for the teacher's own presses in a teacher match (no outcome array yet): 3 good, 4 bad at the
    labelled fighter's attack presses (brawl_lab.state_outcome.outcomes, from the record's held masks and damage),
    -1 elsewhere, so every tick keeps its cross-entropy and attack_loss also scores the presses."""
    from .state_outcome import outcomes
    view = labelled_view(rec)
    if view is None or "outcome" in rec:
        return
    rows, codes = outcomes(rec["mask"].astype(np.int64), rec["ff"][..., 5].astype(np.float64), view)
    out = np.full(rec["mask"].shape, -1, np.int8)
    out[rows[codes > 0], view] = codes[codes > 0] + 2
    rec["outcome"] = out


def add_neutral_outcomes(rec):
    """In a policy match with outcome labels (brawl_lab.state_outcome): code 5 at the labelled fighter's attack presses
    that neither landed first nor were hit first (the converter leaves them 0, like ticks without a press)."""
    from .state_outcome import outcomes
    view = labelled_view(rec)
    if view is None or "outcome" not in rec:
        return
    rows, codes = outcomes(rec["mask"].astype(np.int64), rec["ff"][..., 5].astype(np.float64), view)
    neutral = rows[codes == 0]
    rec["outcome"][neutral[rec["outcome"][neutral, view] == 0], view] = 5


def attack_loss(logits, current, outcome, scored, floor=0.02, teacher_weight=1.0, center=False, air=None, nxt=None,
                neutral=0.0):
    """--outcome-loss attack: a policy-gradient step on one decision, starting an attack at the next tick or not, at
    labelled presses: the policy's own (outcome codes 1 good, 2 bad; brawl_lab.state_outcome) and, with
    --teacher-outcome-weight, the teacher's (3, 4; add_teacher_outcomes). Advantage A = +1 where the press landed
    first, -1 where it was hit first (minus its mean per source with `center`, so a source with more good than bad
    presses doesn't raise the attack rate); the loss is -A log p(start), with p(start) the head-1 probability of any
    mask that presses a new attack button. It doesn't say what to do instead. Bad presses stop pushing once p(start)
    is below `floor`. Teacher presses count `teacher_weight` times a policy press. With `air` (own fighter airborne,
    [B, seq]) and `nxt` (own mask at the next tick): an airborne Heavy press is a recovery or a ground pound, not an
    attack, so it isn't scored, and in the air p(start) counts Light presses only. Returns (mean loss, presses)."""
    seq = current.shape[1]
    o = outcome[:, 1:1 + seq]
    pick = (o > 0) & scored
    if air is not None:
        new = nxt & ~current
        pick = pick & ~(air & ((new & HEAVY_BIT) != 0) & ((new & LIGHT_BIT) == 0))
    n = int(pick.sum())
    if not n:
        return logits.new_zeros(()), 0
    lg = logits[:, :, 0][pick].float()
    start = attack_starts(lg.device)[current[pick]]
    if air is not None:
        start = torch.where(air[pick][:, None], attack_starts(lg.device, LIGHT_BIT)[current[pick]], start)
    logp = torch.logsumexp(lg.masked_fill(~start, -math.inf), -1) - torch.logsumexp(lg, -1)
    code = o[pick].long()
    teacher = (code == 3) | (code == 4)
    adv = torch.where((code == 1) | (code == 3), 1.0, torch.where(code == 5, neutral, -1.0))
    if center:
        for src in (teacher, ~teacher):
            if src.any():
                adv = torch.where(src, adv - adv[src].mean(), adv)
    w = torch.where(teacher, teacher_weight, 1.0)
    # -A log p; for A < 0 the push stops below the floor (log p clamped there, so no gradient)
    loss = torch.where(adv >= 0, -adv * logp, -adv * logp.clamp(min=math.log(floor)))
    return (w * loss).sum() / w.sum(), n


def losses(logits, targets, scored, weights, tick=None):
    """Weighted mean cross-entropy over heads at scored ticks (times the tick weights, if any), and the per-head means."""
    per = F.cross_entropy(logits.float().flatten(0, 2), targets.flatten(), reduction="none").view(targets.shape)
    m = scored[..., None].float()
    if tick is not None:
        m = m * tick
    head = (per * m).sum((0, 1)) / m.sum((0, 1)).clamp(min=1)
    return (head * weights).sum() / weights.sum(), head


@torch.no_grad()
def evaluate(model, chunks, seq, chunk, burn, device, amp, batch_size=32):
    model.eval()
    total, by_level = collections.Counter(), collections.defaultdict(collections.Counter)
    head_sum = torch.zeros(chunk, dtype=torch.float64)
    for i in range(0, len(chunks), batch_size):
        inputs, y, current, scored = split_batch(stack(chunks[i:i + batch_size], seq), seq, chunk, burn, device)
        with torch.autocast(device.split(":")[0], dtype=amp, enabled=amp is not None):
            logits = model(inputs)
        logits = logits.float()
        per = F.cross_entropy(logits.flatten(0, 2), y.flatten(), reduction="none").view(y.shape)
        head_sum += (per * scored[..., None]).sum((0, 1)).cpu().double()
        s = scored
        logp = logits[:, :, 0].log_softmax(-1)
        y1 = y[..., 0]
        nll = per[..., 0]
        p_stay = logp.gather(-1, current[..., None])[..., 0].exp().clamp(1e-6, 1 - 1e-6)
        changed = y1 != current
        timing = torch.where(changed, -torch.log1p(-p_stay), -torch.log(p_stay))
        pred = logp.argmax(-1)
        pred_changed = pred != current
        choice = logp.scatter(-1, current[..., None], -math.inf).argmax(-1)
        th = threat(inputs)
        stats = {"n": torch.ones_like(nll), "nll": nll, "timing": timing, "correct": pred == y1, "repeat": ~changed,
                 "changed": changed, "change_correct": (pred == y1) & changed, "pred_changed": pred_changed,
                 "both_changed": pred_changed & changed, "choice_correct": (choice == y1) & changed,
                 "threat": th, "threat_nll": nll * th, "changed_nll": nll * changed}
        for k, v in stats.items():
            total[k] += (v.float() * s).sum().item()
        level = inputs["static"][:, 3]
        for lv in level.unique().tolist():
            pick = (level == lv)[:, None] & s
            for k in ("n", "correct", "changed", "change_correct", "nll"):
                by_level[LEVELS.get(lv, str(lv))][k] += (stats[k].float() * pick).sum().item()
    model.train()
    n, changes = max(total["n"], 1), max(total["changed"], 1)
    return {"loss": total["nll"] / n, "loss_heads": (head_sum / n).tolist(), "loss_timing": total["timing"] / n,
            "loss_choice": (total["nll"] - total["timing"]) / n, "accuracy": total["correct"] / n,
            "baseline_repeat_accuracy": total["repeat"] / n, "changed_share": total["changed"] / n,
            "change_accuracy": total["change_correct"] / changes, "change_recall": total["both_changed"] / changes,
            "change_precision": total["both_changed"] / max(total["pred_changed"], 1),
            "change_choice_accuracy": total["choice_correct"] / changes,
            "loss_changed": total["changed_nll"] / changes, "threat_share": total["threat"] / n,
            "loss_threat": total["threat_nll"] / max(total["threat"], 1),
            "by_level": {lv: {"loss": c["nll"] / max(c["n"], 1), "accuracy": c["correct"] / max(c["n"], 1),
                              "change_accuracy": c["change_correct"] / max(c["changed"], 1)}
                         for lv, c in sorted(by_level.items())},
            "targets": int(n)}


def flatten(metrics, prefix):
    out = {}
    for k, v in metrics.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}/{k}"))
        elif isinstance(v, list):
            out.update({f"{prefix}/{k}_{i + 1}": x for i, x in enumerate(v)})
        else:
            out[f"{prefix}/{k}"] = v
    return out


def param_groups(model, weight_decay):
    """Weight decay on linear-layer weights only (not embeddings, norms or biases)."""
    decay = [m.weight for m in model.modules() if isinstance(m, torch.nn.Linear)]
    ids = {id(p) for p in decay}
    other = [p for p in model.parameters() if id(p) not in ids]
    return [{"params": decay, "weight_decay": weight_decay}, {"params": other, "weight_decay": 0.0}]


RESUME_FIXED = ("width", "layers", "heads", "window", "seq", "burn", "chunk", "chunk_weight", "steps", "batch_size", "lr",
                "warmup", "min_lr_ratio", "weight_decay", "train_split", "train_shards")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", type=Path, help="Directory with <split>-NNN.tar/.json shards")
    parser.add_argument("--train-manifest", type=Path, help="Instead of --shards: a manifest of local .npz matches")
    parser.add_argument("--init", type=Path, help="Start from this checkpoint's weights (architecture and vocab too)")
    parser.add_argument("--extra-manifest", type=Path, nargs="+", help="DAgger matches (brawl_lab.state_dagger manifests)")
    parser.add_argument("--extra-frac", type=float, default=0.5, help="Share of every batch from --extra-manifest")
    parser.add_argument("--extra-val-matches", type=int, default=64)
    parser.add_argument("--extra-val-manifest", type=Path, nargs="+",
                        help="Score the val split of these manifests as \"extra\" (default: --extra-manifest's)")
    parser.add_argument("--vocab", type=Path, help="Legend/stage vocabulary JSON (default: <shards>/vocab.json)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--train-shards", type=int, help="Use only the first N train shards (each a random sample)")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--heads", type=int, default=0, help="Default: width / 64")
    parser.add_argument("--window", type=int, default=128, help="Attention window per layer, ticks (128 = 2.05 s)")
    parser.add_argument("--seq", type=int, default=512, help="Ticks per training chunk")
    parser.add_argument("--burn", type=int, default=0, help="Context-only ticks at the start of a chunk (default: window)")
    parser.add_argument("--chunk", type=int, default=4, help="Heads: held masks at t+1 .. t+chunk")
    parser.add_argument("--chunk-weight", type=float, default=0.5, help="Loss weight of heads 2..chunk (head 1 = 1)")
    parser.add_argument("--threat-weight", type=float, default=0.0,
                        help="Extra loss weight on ticks where the opponent attacks within --threat-distance")
    parser.add_argument("--threat-distance", type=float, default=THREAT_DISTANCE)
    parser.add_argument("--change-weight", type=float, default=0.0,
                        help="Extra loss weight on targets that differ from the current own mask")
    parser.add_argument("--outcome-weight", type=float, default=20.0,
                        help="Loss weight of a labelled attack press in outcome matches (brawl_lab.state_outcome)")
    parser.add_argument("--teacher-outcome-weight", type=float, default=0.0,
                        help="With --outcome-loss attack: also score the teacher's presses in --extra-manifest matches")
    parser.add_argument("--outcome-skip-recovery", action="store_true",
                        help="attack_loss: leave out airborne Heavy presses (recoveries, ground pounds)")
    parser.add_argument("--outcome-neutral", type=float, default=0.0,
                        help="attack_loss: advantage of a policy press that neither landed nor was hit (0: unused)")
    parser.add_argument("--outcome-center", action="store_true",
                        help="attack_loss: subtract the mean advantage per source (policy, teacher)")
    parser.add_argument("--outcome-loss", choices=["target", "attack"], default="target",
                        help="target: cross-entropy on the outcome labels (round 8); attack: attack_loss")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=128, help="Chunks per step")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--amp", choices=["bf16", "none"], default="bf16")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                        ("mps" if torch.backends.mps.is_available() else "cpu"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pool", type=int, default=32, help="Matches held per loader worker")
    parser.add_argument("--val-matches", type=int, default=256)
    parser.add_argument("--val-per-match", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--ckpt-every", type=int, default=5000)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cache-test", action="store_true", help="Check cached steps against the full pass at the end")
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-group")
    parser.add_argument("--run-name")
    parser.add_argument("--resume", action="store_true",
                        help="Continue the run in --out from its last.pt (model, optimizer, schedule, step, metrics), "
                             "or start it if there is none")
    parser.add_argument("--save-minutes", type=float, default=15, help="Write last.pt at least this often")
    args = parser.parse_args()
    if not args.shards and not args.train_manifest:
        raise SystemExit("give --shards or --train-manifest")
    init = torch.load(args.init, map_location="cpu", weights_only=False) if args.init else None
    if init:
        for k in ("width", "layers", "heads", "window", "chunk"):
            setattr(args, k, init["config"][k])
    args.burn = args.burn or args.window
    args.heads = args.heads or max(1, args.width // 64)
    args.out.mkdir(parents=True, exist_ok=args.resume)
    state = None
    if args.resume and (args.out / "last.pt").exists():
        state = torch.load(args.out / "last.pt", map_location="cpu", weights_only=False)
        changed = {k: (state["args"].get(k), v) for k, v in vars(args).items() if k in RESUME_FIXED
                   and state["args"].get(k) != (str(v) if isinstance(v, Path) else v)}
        if changed:
            raise SystemExit(f"--resume with different settings: {changed}")
        print(json.dumps({"resumed_from_step": state["step"]}), flush=True)
    torch.manual_seed(args.seed)
    if args.vocab:
        vocab = json.loads(args.vocab.read_text())
    elif init:
        vocab = init["vocab"]
    elif args.shards:
        vocab = json.loads((args.shards / "vocab.json").read_text())
    else:
        vocab = v5.make_vocab(json.loads(args.train_manifest.read_text()))
    if args.train_manifest:
        train_entries, train_shards = load_manifest(args.train_manifest, args.train_split), None
        val_entries = load_manifest(args.train_manifest, "val")
    else:
        train_entries, train_shards = load_index(args.shards, args.train_split, args.train_shards)
        val_entries, val_shards = load_index(args.shards, "val")
    if not train_entries or not val_entries:
        raise SystemExit(f"no matches found in {args.shards or args.train_manifest}")
    extra = [e for m in args.extra_manifest or [] for e in load_manifest(m, "train")]
    extra_val_entries = [e for m in args.extra_val_manifest or args.extra_manifest or [] for e in load_manifest(m, "val")]
    started = time.time()
    val = val_chunks(val_entries, vocab, args.seq, args.chunk, args.val_matches, args.val_per_match)
    extra_val = val_chunks(extra_val_entries, vocab, args.seq, args.chunk, args.extra_val_matches, args.val_per_match,
                           labelled=True) if extra_val_entries else []
    train_ticks = sum(e["ticks"] for e in train_entries)
    info = {"train_matches": len(train_entries), "train_hours": round(train_ticks * 16 / 3.6e6, 1),
            "train_shards": train_shards, "val_chunks": len(val), "val_seconds": round(time.time() - started, 1)}
    if args.extra_manifest or args.extra_val_manifest:
        info.update(extra_matches=len(extra), extra_hours=round(sum(e["ticks"] for e in extra) * 16 / 3.6e6, 2),
                    extra_val_matches=len(extra_val_entries), extra_val_chunks=len(extra_val),
                    init=str(args.init) if args.init else None)
    model = v5.Policy(len(vocab["legends"]), len(vocab["stages"]), args.width, args.layers, args.heads, args.window,
                      args.chunk, args.dropout).to(args.device)
    params = sum(p.numel() for p in model.parameters())
    embed = sum(m.weight.numel() for m in model.modules() if isinstance(m, torch.nn.Embedding))
    info.update(params=params, embedding_params=embed, device=args.device)
    print(json.dumps(info), flush=True)
    fused = args.device.startswith("cuda")
    optim = torch.optim.AdamW(param_groups(model, args.weight_decay), lr=args.lr, betas=(0.9, 0.95), fused=fused)
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lambda i: min(1.0, (i + 1) / args.warmup) * (
        args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, i / args.steps)))))
    if init and not state:
        model.load_state_dict(init["model"])
    if state:
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optim"])
        sched.load_state_dict(state["sched"])
    amp = torch.bfloat16 if args.amp == "bf16" and args.device.split(":")[0] in ("cuda", "mps") else None
    step_model = torch.compile(model) if args.compile else model
    weights = torch.tensor([1.0] + [args.chunk_weight] * (args.chunk - 1), device=args.device)
    stream = Stream(train_entries, vocab, args.seq, args.chunk, args.burn, args.batch_size, args.pool, args.seed,
                    extra, args.extra_frac, teacher_outcomes=args.teacher_outcome_weight > 0,
                    neutral_outcomes=args.outcome_neutral != 0)
    loader = torch.utils.data.DataLoader(stream, batch_size=None, num_workers=args.workers,
                                         pin_memory=args.device.startswith("cuda"),
                                         prefetch_factor=4 if args.workers else None,
                                         persistent_workers=args.workers > 0)
    saved_args = {k: str(v) if isinstance(v, Path) else ([str(x) for x in v] if isinstance(v, list) else v)
                  for k, v in vars(args).items()}
    run = None
    if args.wandb_project:
        import wandb  # only metrics and config are sent; checkpoints and data stay on the volume
        run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, group=args.wandb_group,
                         name=args.run_name or args.out.name, dir=str(args.out), settings=wandb.Settings(console="off"),
                         config={**saved_args, **info, "policy": "v5"},
                         id=state.get("wandb_id") if state else None, resume="allow" if state else None)

    def save(path, step, metrics=None):
        torch.save({"format": "v5", "model": model.state_dict(), "config": model.config(), "vocab": vocab,
                    "args": saved_args, "step": step, "metrics": metrics, "data": info}, path)

    def save_last(step):
        """Everything needed to continue (written to a temporary name first, so a stop mid-write keeps the old one)."""
        tmp = args.out / "last.pt.tmp"
        torch.save({"model": model.state_dict(), "optim": optim.state_dict(), "sched": sched.state_dict(), "step": step,
                    "tokens": tokens, "history": history, "best": best, "args": saved_args,
                    "wandb_id": run.id if run else None}, tmp)
        os.replace(tmp, args.out / "last.pt")

    history, best, tokens, first = [], None, 0, 1
    if state:
        history, best, tokens, first = state["history"], state["best"], state["tokens"], state["step"] + 1
    loss_sum, data_wait, tick, last_save = torch.zeros((), device=args.device), 0.0, time.time(), time.time()
    attack_sum, attack_n = torch.zeros((), device=args.device), 0
    batches = iter(loader)
    if init and first == 1:  # the starting point, on the same validation chunks
        metrics = evaluate(model, val, args.seq, args.chunk, args.burn, args.device, amp)
        if extra_val:
            metrics["extra"] = evaluate(model, extra_val, args.seq, args.chunk, args.burn, args.device, amp)
        metrics.update(step=0, seconds=round(time.time() - started, 1), epochs=0.0)
        history.append(metrics)
        print(json.dumps(metrics), flush=True)
    for step in range(first, args.steps + 1):
        waited = time.time()
        batch = next(batches)
        data_wait += time.time() - waited
        inputs, y, current, scored = split_batch(batch, args.seq, args.chunk, args.burn, args.device)
        with torch.autocast(args.device.split(":")[0], dtype=amp, enabled=amp is not None):
            logits = step_model(inputs)
        loss, _ = losses(logits, y, scored, weights, tick_weights(inputs, y, current, args))
        if args.outcome_loss == "attack" and "outcome" in inputs:
            air = nxt = None
            if args.outcome_skip_recovery:
                air = inputs["fc"][:, :, 0, 1] > 0
                nxt = torch.cat([inputs["mask"][:, 1:, 0].long(), y[:, -1:, 0]], 1)  # the own mask a tick later
            extra_loss, presses = attack_loss(logits, current, inputs["outcome"], scored, air=air, nxt=nxt,
                                              teacher_weight=args.teacher_outcome_weight, center=args.outcome_center,
                                              neutral=args.outcome_neutral)
            loss = loss + args.outcome_weight * extra_loss
            attack_sum += extra_loss.detach()
            attack_n += presses
        optim.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        sched.step()
        tokens += int(scored.sum())
        loss_sum += loss.detach()
        if step % args.log_every == 0:
            now = time.time()
            log = {"step": step, "train/loss": loss_sum.item() / args.log_every, "train/lr": sched.get_last_lr()[0],
                   "train/grad_norm": float(grad_norm), "train/steps_per_second": args.log_every / (now - tick),
                   "train/tokens_per_second": args.log_every * args.batch_size * args.seq / (now - tick),
                   "train/data_wait_share": data_wait / (now - tick), "train/targets_seen": tokens,
                   **({"train/attack_loss": attack_sum.item() / args.log_every, "train/attack_presses": attack_n}
                      if args.outcome_loss == "attack" else {}),
                   "train/epochs": tokens / (2 * train_ticks)}
            if args.device.startswith("cuda"):
                log["train/gpu_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
            print(json.dumps(log), flush=True)
            if run:
                run.log(log, step=step)
            loss_sum.zero_()
            attack_sum.zero_()
            attack_n = 0
            data_wait, tick = 0.0, now
        if step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate(model, val, args.seq, args.chunk, args.burn, args.device, amp)
            if extra_val:
                metrics["extra"] = evaluate(model, extra_val, args.seq, args.chunk, args.burn, args.device, amp)
            metrics.update(step=step, seconds=round(time.time() - started, 1), epochs=tokens / (2 * train_ticks))
            history.append(metrics)
            print(json.dumps(metrics), flush=True)
            if step % args.ckpt_every == 0 or step == args.steps:
                save(args.out / f"ckpt-{step:06d}.pt", step, metrics)
            if best is None or metrics["loss"] < best["loss"]:
                best = metrics
                save(args.out / "policy-best.pt", step, metrics)
            if run:
                run.log(flatten({k: v for k, v in metrics.items() if k not in ("step", "seconds")}, "val"), step=step)
                run.summary.update(flatten({k: v for k, v in best.items() if k != "by_level"}, "best"))
            tick = time.time()  # evaluation time is not training speed
        if step % args.ckpt_every == 0 or time.time() - last_save > args.save_minutes * 60:
            save_last(step)
            last_save = tick = time.time()
    save(args.out / "policy.pt", args.steps, history[-1] if history else None)
    save_last(args.steps)
    result = {"history": history, "best": best, "args": saved_args, "data": info}
    if args.cache_test:
        rec = v5.record_from_npz(Reader().read(val_entries[0]), vocab)
        diff, ok = v5.test_cache(model.float().cpu(), rec, ticks=min(3 * args.window, 600))
        result["cache_test"] = {"max_abs_logit_diff": diff, "ok": ok}
        print(json.dumps(result["cache_test"]), flush=True)
    (args.out / "metrics.json").write_text(json.dumps(result, indent=1))
    if run:
        run.finish()


if __name__ == "__main__":
    main()
