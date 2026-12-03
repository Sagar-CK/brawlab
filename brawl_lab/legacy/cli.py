from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import tarfile

import torch

from .config import load_config
from .models import Policy
from .storage import data_paths, file_hash, load_episode, load_model, save_model


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def bundle(config, checkpoint, train_data, valid_data, output):
    """Prepare a portable archive locally. No network, provisioning, or uploads."""
    project = Path(__file__).resolve().parents[2]
    files = []
    for name in ("brawl_lab", "cloud"):
        files.extend((p, f"project/{p.relative_to(project)}") for p in (project/name).rglob("*")
                     if p.is_file() and "__pycache__" not in p.parts)
    for name in ("pyproject.toml", "uv.lock", "TRAINING.md"):
        files.append((project/name, f"project/{name}"))
    files.append((Path(checkpoint), "project/checkpoints/policy.pt"))
    for split, directory in (("train", train_data), ("valid", valid_data)):
        if directory:
            for index, path in enumerate(data_paths(directory)):
                load_episode(path, config)
                files.append((path, f"project/data/{split}/{index:06d}.npz"))
    clean = {k: v for k, v in config.items() if not k.startswith("_")}
    metadata = json.dumps({"files": {name: file_hash(path) for path, name in files}}, indent=2).encode()
    with Path(output).open("xb") as file, tarfile.open(fileobj=file, mode="w:gz") as archive:
        for path, name in files:
            archive.add(path, arcname=name, recursive=False)
        for name, data in (("project/configs/train.json", json.dumps(clean, indent=2).encode()),
                           ("project/BUNDLE_MANIFEST.json", metadata)):
            item = tarfile.TarInfo(name)
            item.size = len(data)
            archive.addfile(item, io.BytesIO(data))
    return {"bundle": str(Path(output).resolve()), "files": len(files), "uploaded": False}


def main():
    parser = argparse.ArgumentParser(description="Brawl Lab: offline training by default; live control requires explicit opt-in.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("replay-audit")
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p = sub.add_parser("replay-decode", help="Decode unique replay files into a new output directory")
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p = sub.add_parser("replay-export")
    p.add_argument("--capture", required=True, type=Path)
    p.add_argument("--replay", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--controllers", required=True, choices=["bot_vs_bot", "human_vs_bot", "human_vs_human", "scripted_vs_bot", "unknown"])
    p.add_argument("--playback-speed", type=float, default=1.)
    p = sub.add_parser("replay-split")
    p.add_argument("--data", required=True, type=Path, nargs="+")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("replay-review", help="Render held-out predictions from two trained world models")
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--action-free-checkpoint", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--allow-provisional", action="store_true")
    p.add_argument("--horizon", type=positive, default=3)
    for name in ("train-bc", "train-replay-world"):
        p = sub.add_parser(name)
        data = p.add_mutually_exclusive_group(required=True)
        data.add_argument("--split", type=Path)
        data.add_argument("--smoke-data", type=Path, help="Overfit check on one match; no held-out result")
        p.add_argument("--out", required=True, type=Path)
        p.add_argument("--allow-provisional", action="store_true")
        p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
        p.add_argument("--epochs", type=positive, default=3)
        p.add_argument("--batch-size", type=positive, default=32)
        p.add_argument("--max-updates", type=positive, default=200)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--horizon", type=positive, default=3)
        if name == "train-replay-world":
            p.add_argument("--action-free", action="store_true", help="Train the same predictor without input buttons")
        else:
            p.add_argument("--balance-buttons", action="store_true", help="Weight active labels using training-only class counts")
    for name in ("init-policy", "pool-add", "inspect-data", "inspect-calibration", "train-ppo", "train-world", "collect", "evaluate", "bundle"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True, type=Path)
        if name in {"init-policy", "train-ppo", "train-world", "collect", "evaluate", "bundle"}:
            p.add_argument("--out", required=True, type=Path)
        if name in {"pool-add", "train-ppo", "collect", "evaluate", "bundle"}:
            p.add_argument("--checkpoint", required=True, type=Path)
        if name in {"pool-add", "collect", "evaluate"}:
            p.add_argument("--pool", required=True, type=Path)
        if name in {"inspect-data", "train-ppo"}:
            p.add_argument("--data", required=True, type=Path)
        if name in {"train-world", "bundle"}:
            p.add_argument("--train-data", required=True, type=Path)
            p.add_argument("--valid-data", type=Path, required=name == "train-world")
        if name in {"init-policy", "train-ppo", "train-world", "collect", "evaluate"}:
            p.add_argument("--seed", type=int, default=0)
        if name in {"train-ppo", "train-world"}:
            p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
            p.add_argument("--epochs", type=positive, default=4 if name == "train-ppo" else 5)
            p.add_argument("--batch-size", type=positive, default=128 if name == "train-ppo" else 16)
        if name == "train-world":
            p.add_argument("--horizon", type=positive, default=3)
        if name in {"collect", "evaluate"}:
            p.add_argument("--live-approved", action="store_true", help="Only after explicit user approval for this live session")
            p.add_argument("--steps", type=positive, default=1024)
            p.add_argument("--window-id", type=int)
        if name == "evaluate":
            p.add_argument("--world-checkpoint", type=Path, help="Use short visual lookahead instead of direct policy actions")
        if name == "inspect-calibration":
            p.add_argument("--image", required=True, type=Path)
    args = parser.parse_args()
    if args.command.startswith("replay-") or args.command in {"train-bc", "train-replay-world"}:
        from .replay_data import inventory, decode_directory, export_capture, split_matches
        if args.command == "replay-audit":
            result = inventory(args.data, args.out)
        elif args.command == "replay-decode":
            result = decode_directory(args.data, args.out)
        elif args.command == "replay-export":
            result = export_capture(args.capture, args.replay, args.out, controller_provenance=args.controllers,
                                    playback_speed=args.playback_speed)
        elif args.command == "replay-split":
            result = split_matches(args.data, args.out, seed=args.seed)
        elif args.command == "replay-review":
            from .replay_review import review_predictions
            result = review_predictions(args.data, args.checkpoint, args.action_free_checkpoint, args.out,
                                        allow_provisional=args.allow_provisional, horizon=args.horizon)
        else:
            from .replay_train import train_replay
            result = train_replay("bc" if args.command == "train-bc" else "world", args.out,
                split_path=args.split, smoke_data=args.smoke_data, allow_provisional=args.allow_provisional,
                device=args.device, epochs=args.epochs, batch_size=args.batch_size, max_updates=args.max_updates,
                horizon=args.horizon, seed=args.seed, action_free=getattr(args, "action_free", False),
                balance_buttons=getattr(args, "balance_buttons", False))
        print(json.dumps(result, indent=2))
        return
    config = load_config(args.config)
    if hasattr(args, "out") and args.out.exists():
        parser.error("Output already exists; use a new path")
    if args.command == "init-policy":
        torch.manual_seed(args.seed)
        save_model(args.out, Policy(len(config["actions"])), "policy", config, iteration=0,
                   initialization="random", seed=args.seed, consumed_rollouts=[])
        result = {"checkpoint": str(args.out), "sha256": file_hash(args.out), "trained": False}
    elif args.command == "pool-add":
        load_model(args.checkpoint, config)
        args.pool.parent.mkdir(parents=True, exist_ok=True)
        pool = json.loads(args.pool.read_text()) if args.pool.exists() else {"format": 1, "opponents": []}
        sha = file_hash(args.checkpoint)
        if not any(entry["sha256"] == sha for entry in pool["opponents"]):
            pool["opponents"].append({"checkpoint": os.path.relpath(args.checkpoint.resolve(), args.pool.parent.resolve()), "sha256": sha})
            temp = args.pool.with_suffix(".tmp")
            temp.write_text(json.dumps(pool, indent=2))
            temp.replace(args.pool)
        result = {"opponents": len(pool["opponents"])}
    elif args.command == "inspect-data":
        episodes = [load_episode(path, config)[0] for path in data_paths(args.data)]
        result = {"files": len(episodes), "steps": sum(len(e["actions"]) for e in episodes), "source": "real_brawlhalla_macos"}
    elif args.command == "inspect-calibration":
        from .perception import TemplateObserver
        observer = TemplateObserver(Path(config["_directory"]) / config["calibration"])
        result = vars(observer.read(args.image))
    elif args.command == "train-ppo":
        from .train import train_ppo
        result = train_ppo(config, args.checkpoint, args.data, args.out, epochs=args.epochs,
                           batch_size=args.batch_size, device=args.device, seed=args.seed)
    elif args.command == "train-world":
        from .train import train_world
        result = train_world(config, args.train_data, args.valid_data, args.out, epochs=args.epochs,
                             batch_size=args.batch_size, device=args.device, seed=args.seed, horizon=args.horizon)
    elif args.command in {"collect", "evaluate"}:
        from .collect import collect
        result = collect(config, args.checkpoint, args.pool, args.out, steps=args.steps, seed=args.seed,
                         live_approved=args.live_approved, window_id=args.window_id,
                         evaluate=args.command == "evaluate", world_path=getattr(args, "world_checkpoint", None))
    else:
        result = bundle(config, args.checkpoint, args.train_data, args.valid_data, args.out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
