"""Train the entity policy and its pooled control using identical indexed batches.

Fresh training by default; --init accepts only v6 checkpoints. --resume restores
model, optimizer, schedule and RNG, while indexed data resumes at the next batch.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import state_v5 as v5, state_v6 as v6, v6_assets, v6_data as data
from .v6_data import load_index, load_manifest
from .v6_tracking import Tracking

LIGHT_BIT = 1 << 4
HEAVY_BIT = 1 << 5
ATTACK_BITS = LIGHT_BIT | HEAVY_BIT
_starts = {}


def attack_starts(device, bits=ATTACK_BITS):
    """[1024 held now, 1024 next] bool: the next mask presses one of `bits` not held now."""
    if (device, bits) not in _starts:
        m = torch.arange(v5.MASKS, device=device)
        _starts[device, bits] = (m[None, :] & ~m[:, None] & bits) != 0
    return _starts[device, bits]


def attack_loss(logits, current, outcome, scored, floor=0.02, teacher_weight=1.0, center=False, air=None, nxt=None,
                neutral=0.0):
    """Optional auxiliary policy-gradient loss on labelled attack starts."""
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
    loss = torch.where(adv >= 0, -adv * logp, -adv * logp.clamp(min=math.log(floor)))
    return (w * loss).sum() / w.sum(), n


def param_groups(model, weight_decay):
    """Weight decay on linear-layer weights only (not embeddings, norms or biases)."""
    decay = [m.weight for m in model.modules() if isinstance(m, torch.nn.Linear)]
    ids = {id(p) for p in decay}
    other = [p for p in model.parameters() if id(p) not in ids]
    return [{"params": decay, "weight_decay": weight_decay}, {"params": other, "weight_decay": 0.0}]


def implementation_source():
    return {name: Path(__file__).with_name(name).read_text() for name in
            ("state_v5.py", "state_v6.py", "v6_data.py", "v6_assets.py", "train_v6.py", "v6_tracking.py")}


def atomic_save(value, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def autocast(device, amp):
    return torch.autocast(device.split(":")[0], dtype=torch.bfloat16) if amp and device.startswith("cuda") else contextlib.nullcontext()


@torch.no_grad()
def evaluate(model, chunks, args):
    model.eval()
    loss_sum = torch.zeros(args.chunk, device=args.device)
    counts = torch.zeros_like(loss_sum)
    stats = np.zeros(6, np.float64)
    for start in range(0, len(chunks), args.micro_batch):
        inputs, target, valid, _, _ = data.split(data.stack(chunks[start:start + args.micro_batch]), args.seq,
                                                args.chunk, args.context_only_ticks, args.device)
        with autocast(args.device, args.amp):
            logits = model(inputs)
        loss = F.cross_entropy(logits.float().flatten(0, 2), target.flatten(), reduction="none").view_as(target)
        loss_sum += (loss * valid).sum((0, 1))
        counts += valid.sum((0, 1))
        pred, truth, current, mask = logits[:, :, 0].argmax(-1), target[..., 0], inputs["mask"][..., 0], valid[..., 0]
        changed = truth != current
        stats += np.array([int(x.sum()) for x in [mask, (pred == truth) & mask, ~changed & mask,
                            changed & mask, (pred == truth) & changed & mask, (pred != current) & changed & mask]])
    if counts.min().item() == 0:
        raise ValueError("validation has no supervised targets")
    heads = (loss_sum / counts).tolist()
    model.train()
    return dict(loss=heads[0], loss_heads=heads, targets=int(stats[0]), accuracy=float(stats[1] / stats[0]),
                baseline_repeat_accuracy=float(stats[2] / stats[0]), changed_share=float(stats[3] / stats[0]),
                change_accuracy=float(stats[4] / max(1, stats[3])), change_recall=float(stats[5] / max(1, stats[3])))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--shards", type=Path)
    source.add_argument("--train-manifest", type=Path)
    p.add_argument("--assets", type=Path, default=Path("data/state/v6-assets.json"))
    p.add_argument("--vocab", type=Path)
    p.add_argument("--exclude-recordings", type=Path)
    p.add_argument("--data-contract", type=Path, help="Frozen matches, Chosen perspectives and recording hashes")
    p.add_argument("--evaluation-schedule", type=Path, help="Reserved final game seeds; never train or tune on these")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--init", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--variant", choices=["entity", "pooled"], default="entity")
    p.add_argument("--input-ablation", choices=v6.INPUT_ABLATIONS, default="none")
    p.add_argument("--context-only-ticks", type=int,
                   help="Unscored prefix for windows starting mid-match (default: history minus one)")
    for name, default in [("width", 512), ("layers", 8), ("heads", 8), ("history", 32), ("chunk", 4),
                          ("entity-width", 256), ("entity-layers", 2), ("entity-heads", 8), ("seq", 256),
                          ("batch-size", 128), ("micro-batch", 8), ("steps", 1000), ("seed", 0), ("workers", 4),
                          ("pool", 32), ("warmup", 100), ("eval-every", 1000), ("save-every", 1000),
                          ("log-every", 10), ("val-matches", 64), ("val-per-match", 2)]:
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--extra-manifest", type=Path, nargs="*")
    p.add_argument("--extra-frac", type=float, default=.25)
    p.add_argument("--outcome-manifest", type=Path, nargs="*",
                   help="Policy matches with attack-outcome labels (brawl_lab.state_outcome), added to the extra source")
    p.add_argument("--outcome-repeat", type=int, default=1,
                   help="List the outcome matches this many times in the extra source (v5's att05 listed them twice)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-schedule", choices=["cosine", "constant"], default="cosine")
    p.add_argument("--checkpoint-seconds", type=float, nargs="*", default=[],
                   help="Save and evaluate at the first completed step after each elapsed training time")
    p.add_argument("--weight-decay", type=float, default=.1)
    p.add_argument("--chunk-weight", type=float, default=.5)
    p.add_argument("--attack-weight", type=float, default=0, help="Optional later attack outcome loss; default off")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--max-seconds", type=float, default=0, help="Graceful stop/checkpoint; Modal also has a hard timeout")
    p.add_argument("--stop-after-step", type=int, default=0,
                   help="Pause at this absolute optimizer step without changing --steps or the LR schedule; 0 disables")
    p.add_argument("--wandb-project")
    p.add_argument("--wandb-entity")
    p.add_argument("--wandb-group", default="v6")
    return p


def main(argv=None, *, allocation=None, expected_data=None):
    a = parser().parse_args(argv)
    if allocation and (a.init or a.resume or a.max_seconds or a.stop_after_step):
        raise ValueError("allocation endpoints require a fresh run with a single stopping clock")
    if a.init and a.resume:
        raise ValueError("use --init for a new stage or --resume for a stopped run")
    if a.resume and not (a.out / "last.pt").is_file():
        raise ValueError("--resume requires an existing last.pt; it never silently starts a fresh model")
    for k in ("seq", "batch_size", "micro_batch", "steps", "warmup", "eval_every", "save_every", "log_every", "val_matches"):
        if getattr(a, k) <= 0:
            raise ValueError(f"{k} must be positive")
    init = torch.load(a.init, map_location="cpu", weights_only=False) if a.init else None
    if init:
        if init.get("format") != "v6":
            raise ValueError("--init requires v6 weights")
        for k, v in init["config"].items():
            setattr(a, k, v)
    if a.seq < a.history or a.batch_size % a.micro_batch:
        raise ValueError("seq must cover history; batch-size must divide into micro-batches")
    if a.context_only_ticks is None:
        a.context_only_ticks = a.history - 1
    if not a.history - 1 <= a.context_only_ticks < a.seq:
        raise ValueError("context-only ticks must cover the model history and leave a scored target")
    if not 0 <= a.stop_after_step <= a.steps:
        raise ValueError("stop-after-step must be between 0 and steps")
    a.out.mkdir(parents=True, exist_ok=a.resume)
    saved_args = {k: str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v for k, v in vars(a).items()}
    if a.input_ablation == "none":
        saved_args.pop("input_ablation")  # Preserve the configuration of earlier unmasked runs on resume.
    assets = v6_assets.load(a.assets)
    if a.vocab:
        vocab = json.loads(a.vocab.read_text())
    elif init:
        vocab = init["vocab"]
    elif a.shards:
        vocab = json.loads((a.shards / "vocab.json").read_text())
    else:
        vocab = v5.make_vocab(json.loads(a.train_manifest.read_text()))
    if init and (init["vocab"] != vocab or init["assets"] != assets):
        raise ValueError("init vocabulary/assets mismatch")
    if a.shards:
        train, _ = load_index(a.shards, "train")
        val_entries, _ = load_index(a.shards, "val")
    else:
        train, val_entries = [load_manifest(a.train_manifest, s) for s in ("train", "val")]
    extra = [e for path in a.extra_manifest or [] for e in load_manifest(path, "train")]
    extra_val = [e for path in a.extra_manifest or [] for e in load_manifest(path, "val")]
    exclusions = json.loads(a.exclude_recordings.read_text()) if a.exclude_recordings else {"matches": []}
    excluded_names = {e["name"] for e in exclusions["matches"]}
    train, val_entries, extra, extra_val = [[e for e in group if e["name"] not in excluded_names]
                                           for group in (train, val_entries, extra, extra_val)]
    contract = json.loads(a.data_contract.read_text()) if a.data_contract else None
    if contract:
        if a.extra_manifest or a.outcome_manifest:
            raise ValueError("the frozen expert contract does not allow additional sources")
        train, val_entries = [data.apply_contract(es, contract, s) for es, s in [(train, "train"), (val_entries, "val")]]
    evaluation = json.loads(a.evaluation_schedule.read_text()) if a.evaluation_schedule else []
    reserved_seeds = {e["seed"] for e in evaluation}
    outcome = [e for path in a.outcome_manifest or [] for e in load_manifest(path, "train")]
    outcome = [e for e in outcome if e["name"] not in excluded_names]
    if a.outcome_repeat < 1:
        raise ValueError("outcome-repeat must be positive")
    for source in (train, extra + outcome):
        if len({e["name"] for e in source}) != len(source):
            raise ValueError("duplicate matches in training source")
    extra += outcome * a.outcome_repeat  # intentional repeats: the only duplicates allowed
    if {e["name"] for e in train + extra} & {e["name"] for e in val_entries + extra_val}:
        raise ValueError("train/validation overlap")
    info = {k: data.fingerprint(e) for k, e in [("train_sha256", train), ("val_sha256", val_entries),
                                              ("extra_sha256", extra), ("extra_val_sha256", extra_val)]}
    info.update(train_matches=len(train), val_matches=len(val_entries), extra_matches=len(extra),
                assets_sha256=assets["sha256"], train_ticks=sum(e["ticks"] for e in train),
                exclusions_sha256=v6_assets.digest(exclusions), evaluation_sha256=v6_assets.digest(evaluation))
    if contract:
        info["contract_sha256"] = v6_assets.digest(contract)
    if expected_data and any(info.get(k) != v for k, v in expected_data.items()):
        raise ValueError("training data differs from the frozen confirmation manifest")
    source = implementation_source()
    if allocation:
        source["allocation_endpoints.py"] = Path(__file__).with_name("allocation_endpoints.py").read_text()
    info["implementation_sha256"] = v6_assets.digest(source)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.manual_seed(a.seed)
    cfg = {k: getattr(a, k) for k in ("width", "layers", "heads", "history", "chunk", "entity_width", "entity_layers", "entity_heads", "variant")}
    if a.input_ablation != "none":
        cfg["input_ablation"] = a.input_ablation
    model = v6.Policy(vocab, assets, **cfg).to(a.device)
    optim = torch.optim.AdamW(param_groups(model, a.weight_decay), lr=a.lr, betas=(.9, .95), fused=a.device.startswith("cuda"))
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lambda i: min(1., (i + 1) / a.warmup) *
        (1. if a.lr_schedule == "constant" else (.1 + .9 * .5 * (1 + math.cos(math.pi * min(1., i / a.steps))))))
    first, targets_seen, best, history = 0, 0, None, []
    state = None
    if init:
        model.load_state_dict(init["model"])
    if a.resume and (a.out / "last.pt").exists():
        state = torch.load(a.out / "last.pt", map_location="cpu", weights_only=False)
        # Initialization belongs to the original stage; a resume uses last.pt.
        saved_args["init"] = state["args"].get("init")
        mutable = {"resume", "out", "device", "workers", "max_seconds", "stop_after_step", "compile",
                   "wandb_project", "wandb_entity", "wandb_group"}
        changed = {k: (state["args"].get(k), v) for k, v in saved_args.items() if k not in mutable and state["args"].get(k) != v}
        if changed or state["data"] != info or state["vocab"] != vocab or state["assets"] != assets:
            raise ValueError(f"resume configuration/data changed: {changed}")
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optim"])
        sched.load_state_dict(state["sched"])
        first, targets_seen, best, history = state["step"], state["targets_seen"], state["best"], state["history"]
        torch.set_rng_state(state["rng"])
        if a.device.startswith("cuda") and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    if a.stop_after_step and a.stop_after_step <= first:
        raise ValueError("already reached stop-after-step; remove or increase the pause boundary to resume")
    stop_step = a.stop_after_step or a.steps
    (a.out / "config.json").write_text(json.dumps({"args": saved_args, "model": cfg, "data": info}, indent=2))
    (a.out / "source").mkdir(exist_ok=True)
    for name, contents in source.items():
        (a.out / "source" / name).write_text(contents)
    print(json.dumps({"config": cfg, "params": sum(p.numel() for p in model.parameters()), "data": info}), flush=True)
    # Tracker initialization must not advance the restored model RNG stream.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if a.device.startswith("cuda") else []):
        tracking = Tracking(a, {"args": saved_args, "model": cfg, "data": info}, first, history,
                            state.get("wandb_id") if state else None)
    if a.resume:
        print(json.dumps({"resumed_step": first, "scheduler_step": sched.last_epoch,
                          "lr": sched.get_last_lr(), "optimizer_restored": True}), flush=True)
    started = time.perf_counter()
    # Allows plotters to align per-run log seconds with the wrapper's allocation
    # clock, including startup before tracker/model initialization completed.
    (a.out / (f"timing-from-step-{first}.json")).write_text(json.dumps(
        {"started_at": time.time(), "from_step": first, "clock": "seconds in train/validation logs"}, indent=2))
    val = data.validation(val_entries, vocab, assets, a.seq, a.chunk, a.val_matches, a.val_per_match, reserved_seeds)
    xval = data.validation(extra_val, vocab, assets, a.seq, a.chunk, a.val_matches, a.val_per_match, reserved_seeds) if extra_val else None
    batches = data.Batches(train, vocab, assets, a.seq, a.chunk, a.batch_size, stop_step, a.seed, extra,
                           a.extra_frac, a.pool, start=first, excluded_seeds=reserved_seeds)
    loader = torch.utils.data.DataLoader(batches, batch_size=None, shuffle=False, num_workers=a.workers,
                                         pin_memory=a.device.startswith("cuda"), prefetch_factor=2 if a.workers else None,
                                         # Iterator creation draws a worker seed, even with workers=0.
                                         # Keep restarts out of the model's saved RNG stream; batches
                                         # themselves depend only on their absolute index and seed.
                                         generator=torch.Generator().manual_seed(a.seed))
    step_model = torch.compile(model) if a.compile else model
    weights = torch.tensor([1.] + [a.chunk_weight] * (a.chunk - 1), device=a.device)
    weights /= weights.sum()

    def checkpoint(step, full=False):
        value = dict(format="v6", input_precision=v6.INPUT_PRECISION,
                     model=model.state_dict(), config=model.config(), vocab=vocab, assets=assets,
                     args=saved_args, data=info, step=step, targets_seen=targets_seen, best=best, history=history,
                     wandb_id=tracking.id, resume_migrations=state.get("resume_migrations", []) if state else [])
        if full:
            value.update(optim=optim.state_dict(), sched=sched.state_dict(), rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state_all() if a.device.startswith("cuda") else None)
        return value

    def save(step):
        atomic_save(checkpoint(step, True), a.out / "last.pt")

    tick, loss_sum, interval_targets, step = time.perf_counter(), 0., 0, first
    interval_seconds, interval_steps = 0., 0
    time_checkpoints = sorted(set(a.checkpoint_seconds))
    if a.resume and time_checkpoints:
        raise ValueError("time-checkpoint pilots require a fresh run; use step checkpoints for resumable studies")
    if allocation and allocation.due():
        raise TimeoutError("startup consumed the first training window")
    for step, batch in enumerate(loader, first + 1):
        # Normalize over the entire effective batch, so changing micro-batch size
        # does not reweight sparse teacher or attack labels.
        _, _, all_valid, all_outcome, all_scored = data.split(batch, a.seq, a.chunk, a.context_only_ticks, "cpu")
        denom = all_valid.sum((0, 1)).to(a.device).clamp(min=1)
        attack_count = int(((all_outcome[..., 0] > 0) & all_scored).sum())
        optim.zero_grad(set_to_none=True)
        step_loss = 0.
        for lo in range(0, a.batch_size, a.micro_batch):
            micro = {k: v[lo:lo + a.micro_batch] for k, v in batch.items()}
            inputs, target, valid, outcome, scored = data.split(micro, a.seq, a.chunk, a.context_only_ticks, a.device)
            with autocast(a.device, a.amp):
                logits = step_model(inputs)
            per = F.cross_entropy(logits.float().flatten(0, 2), target.flatten(), reduction="none").view_as(target)
            loss = (((per * valid).sum((0, 1)) / denom) * weights).sum()
            if a.attack_weight and attack_count:
                raw_outcome = micro["outcome"].to(a.device)
                aloss, n = attack_loss(logits, inputs["mask"][..., 0].long(), raw_outcome, scored)
                loss = loss + a.attack_weight * aloss * n / attack_count
            loss.backward()
            step_loss += loss.detach().item()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        if not math.isfinite(step_loss) or not math.isfinite(float(grad)):
            raise FloatingPointError(f"non-finite loss/gradient at step {step}")
        optim.step()
        sched.step()
        n = int(all_valid[..., 0].sum())
        targets_seen += n
        interval_targets += n
        loss_sum += step_loss
        interval_seconds += time.perf_counter() - tick
        interval_steps += 1
        if step % a.log_every == 0 or step == a.steps:
            log = dict(step=step, loss=loss_sum / interval_steps,
                       seconds=time.perf_counter() - started, targets_seen=targets_seen,
                       targets_per_second=interval_targets / interval_seconds, grad_norm=float(grad), lr=sched.get_last_lr()[0])
            if a.device.startswith("cuda"):
                log["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
            print(json.dumps(log), flush=True)
            with (a.out / "train.jsonl").open("a") as f:
                f.write(json.dumps(log) + "\n")
            tracking.log("train", log, commit=not (step % a.eval_every == 0 or step == a.steps))
            loss_sum, interval_targets, tick = 0., 0, time.perf_counter()
            interval_seconds, interval_steps = 0., 0
        update_seconds = allocation.elapsed() if allocation else None
        endpoint_due = allocation.due(update_seconds) if allocation else False
        stopping = step >= stop_step or (a.max_seconds > 0 and time.perf_counter() - started >= a.max_seconds)
        if allocation and step == stop_step and not endpoint_due:
            raise RuntimeError("step ceiling reached before allocation endpoint")
        elapsed = update_seconds if allocation else time.perf_counter() - started
        due = [s for s in time_checkpoints if elapsed >= s]
        time_checkpoints = [s for s in time_checkpoints if elapsed < s]
        if step % a.eval_every == 0 or step == a.steps or stopping or due or endpoint_due:
            metrics = evaluate(model, val, a)
            if xval:
                metrics["extra"] = evaluate(model, xval, a)
            metrics.update(step=step, seconds=time.perf_counter() - started, targets_seen=targets_seen)
            history.append(metrics)
            score = metrics.get("extra", metrics)["loss"]
            if best is None or score < best["selection_loss"]:
                best = {**metrics, "selection_loss": score}
                atomic_save(checkpoint(step), a.out / "policy-best.pt")
            print(json.dumps({"validation": metrics}), flush=True)
            tracking.log("val", metrics)
            if due or stopping or endpoint_due:
                path = a.out / f"policy-step-{step:07d}.pt"
                atomic_save(checkpoint(step), path)
                if endpoint_due:
                    allocation.record(path, step, targets_seen, update_seconds, metrics)
                    stopping = allocation.finished
            tick = time.perf_counter()
        if step % a.save_every == 0 or stopping:
            save(step)
            tick = time.perf_counter()
        if stopping:
            break
        tick = time.perf_counter()
    if allocation and not allocation.finished:
        raise RuntimeError("training ended before every allocation checkpoint was saved")
    if not allocation:
        save(step)
    complete = allocation.finished if allocation else step == a.steps
    if complete and not allocation:
        atomic_save(checkpoint(step), a.out / "policy.pt")
    result = dict(complete=complete, step=step, best=best, history=history, data=info, args=saved_args,
                  targets_seen=targets_seen, wall_seconds=time.perf_counter() - started)
    (a.out / "metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("complete", "step", "wall_seconds", "targets_seen")}), flush=True)
    tracking.finish(complete, step)


if __name__ == "__main__":
    main()
