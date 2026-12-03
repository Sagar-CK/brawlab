"""Bundle converted matches (.npz) into tar shards with a byte index, for fast reads on a Modal volume.

Thousands of small files on a Modal volume open at a few per second; a shard is one large file, and the index
(<shard>.json: member name -> [data offset, size], plus ticks and levels from the manifest) lets a reader fetch any
single match with one pread. Matches are spread over the shards of their split in a fixed hash order, so every shard
mixes collector copies, times of night and bot levels. Shards are written one at a time and can be uploaded and
deleted as they finish (--upload), so the local disk never holds more than two.

Usage: python -m brawl_lab.state_shards data/state/collector-v3-manifest.json /tmp/v3-shards \
           --per-shard 2000 [--upload brawl-lab-state:/v3] [--only val-000]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tarfile
import threading
import time
from pathlib import Path


def plan(manifest, per_shard):
    """{shard name: [match entries]}, train/val/test split as in the manifest."""
    by_split = {}
    for m in manifest["matches"]:
        by_split.setdefault(m["split"], []).append(m)
    shards = {}
    for split, matches in sorted(by_split.items()):
        matches.sort(key=lambda m: hashlib.sha1(Path(m["file"]).name.encode()).hexdigest())
        count = max(1, round(len(matches) / per_shard))
        for k in range(count):
            shards[f"{split}-{k:03d}"] = matches[k::count]
    return shards


def write(name, matches, root, out):
    tar_path, index = out / f"{name}.tar", {}
    with tarfile.open(tar_path, "w", format=tarfile.GNU_FORMAT) as tar:
        for m in matches:
            path = root / Path(m["file"]).name
            info = tar.gettarinfo(str(path), arcname=path.name)
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            with open(path, "rb") as f:
                tar.addfile(info, f)
            index[path.name] = {"ticks": m["ticks"], "difficulty": m.get("difficulty"), "stage": m.get("stage")}
    write_index(tar_path, index)
    return tar_path


def write_index(tar_path, index=None):
    """<shard>.json from the tar's own member headers (addfile works on a copy of the TarInfo, so its offsets are
    only known by reading the archive back)."""
    index = index or {}
    with tarfile.open(tar_path, "r") as tar:
        for member in tar:
            index.setdefault(member.name, {}).update(offset=member.offset_data, size=member.size)
    tar_path.with_suffix(".json").write_text(json.dumps({"shard": tar_path.name, "matches": index}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, help="Directory of the .npz files (default: their manifest paths' folder)")
    parser.add_argument("--per-shard", type=int, default=2000)
    parser.add_argument("--upload", help="VOLUME:/dir — upload each shard with `modal volume put`, then delete the tar")
    parser.add_argument("--only", nargs="+", help="Write only these shard names")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    root = args.root or Path(manifest["matches"][0]["file"]).parent
    args.out.mkdir(parents=True, exist_ok=True)
    shards = plan(manifest, args.per_shard)
    names = [n for n in shards if not args.only or n in args.only]
    # val first, so a smoke test can start before the train shards are up
    names.sort(key=lambda n: ({"val": 0, "test": 2}.get(n.split("-")[0], 1), n))
    summary = {name: {"matches": len(shards[name]), "ticks": sum(m["ticks"] for m in shards[name])} for name in shards}
    (args.out / "shards.json").write_text(json.dumps({"manifest": str(args.manifest), "shards": summary}))
    uploads = []

    def upload(name, tar_path):
        volume, directory = args.upload.split(":", 1)
        start = time.time()
        for attempt in range(3):
            done = subprocess.run(["modal", "volume", "put", "--force", volume, str(tar_path), f"{directory}/{tar_path.name}"],
                                  capture_output=True, text=True)
            if done.returncode == 0:
                break
            print(json.dumps({"shard": name, "upload_error": done.stderr[-500:], "attempt": attempt}), flush=True)
            time.sleep(30)
        else:
            raise SystemExit(f"upload of {name} failed")
        subprocess.run(["modal", "volume", "put", "--force", volume, str(tar_path.with_suffix(".json")),
                        f"{directory}/{tar_path.stem}.json"], check=True, capture_output=True)
        seconds = time.time() - start
        print(json.dumps({"shard": name, "uploaded_mb": round(tar_path.stat().st_size / 1e6), "seconds": round(seconds),
                          "mb_per_s": round(tar_path.stat().st_size / 1e6 / seconds, 1)}), flush=True)
        tar_path.unlink()

    for name in names:
        if (args.out / f"{name}.done").exists():
            continue
        start = time.time()
        tar_path = write(name, shards[name], root, args.out)
        print(json.dumps({"shard": name, "matches": len(shards[name]), "mb": round(tar_path.stat().st_size / 1e6),
                          "write_seconds": round(time.time() - start)}), flush=True)
        if args.upload:
            while len([u for u in uploads if u.is_alive()]) >= 1:  # at most one upload while the next shard is written
                time.sleep(1)
            thread = threading.Thread(target=lambda n=name, p=tar_path: (upload(n, p), (args.out / f"{n}.done").touch()))
            thread.start()
            uploads.append(thread)
        else:
            (args.out / f"{name}.done").touch()
    for thread in uploads:
        thread.join()
    if args.upload:
        volume, directory = args.upload.split(":", 1)
        subprocess.run(["modal", "volume", "put", "--force", volume, str(args.out / "shards.json"), f"{directory}/shards.json"],
                       check=True, capture_output=True)
        subprocess.run(["modal", "volume", "put", "--force", volume, str(args.manifest), f"{directory}/manifest.json"],
                       check=True, capture_output=True)
    print(json.dumps({"done": len(names)}), flush=True)


if __name__ == "__main__":
    main()
