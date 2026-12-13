"""Copy verified eight-game batches and saved updates from the existing Boat pilot."""
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile

REMOTE = Path("/home/user/brawl-boat/ppo4096-followup-20261202")
VM = "bx_pkjagpxv"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ready():
    batches = []
    for n in range(1, 33):
        train = f"train-{n:02d}"
        update = f"update-{n:02d}"
        group = REMOTE / train / "batch-01"
        if (group / "rollouts/manifest.json").exists() and (group / "diagnostics/rolling/result.json").exists():
            batches.append(train)
        if (REMOTE / update / "complete.json").exists():
            batches.append(update)
    return batches


def pack(name):
    if name not in ready():
        raise RuntimeError("Requested batch is incomplete")
    out = REMOTE / "selfplay-archives" / (name + ".tar")
    out.parent.mkdir(exist_ok=True)
    if not out.exists():
        part = out.with_suffix(".part")
        with tarfile.open(part, "w") as archive:
            for path in sorted((REMOTE / name).rglob("*")):
                if path.is_file() and not path.is_symlink():
                    archive.add(path, arcname=str(path.relative_to(REMOTE)), recursive=False)
        part.replace(out)
    return digest(out)


def remote(*args):
    cmd = ["boat", "exec", "--timeout", "180", VM, "--", "python3", "-c", Path(__file__).read_text(), *args]
    result = json.loads(subprocess.check_output(cmd, timeout=200))
    if not result["success"] or result["stdoutTruncated"]:
        raise RuntimeError(result["stderr"])
    return result["stdout"].strip()


def collect():
    root = Path(__file__).resolve().parents[2] / "runs/selfplay-256-20261203"
    storage = root / "archives"
    storage.mkdir(parents=True, exist_ok=True)
    with (storage / "collect.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name in json.loads(remote("list")):
            archive = storage / (name + ".tar")
            receipt = archive.with_suffix(".sha256")
            if receipt.exists() and (root / name).is_dir() and archive.is_file():
                continue
            expected = remote("pack", name)
            part = archive.with_suffix(".part")
            subprocess.run(["boat", "scp", f"{VM}:{REMOTE}/selfplay-archives/{archive.name}", str(part)],
                           timeout=480, check=True)
            if digest(part) != expected:
                raise ValueError(f"Archive checksum differs for {name}")
            with tarfile.open(part) as tar:
                if any(not m.isfile() or not m.name.startswith(name + "/") for m in tar):
                    raise ValueError("Unexpected archive member")
                tar.extractall(root, filter="data")
            part.replace(archive)
            receipt.write_text(expected + "\n")
            print(f"Archived and verified {name}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["list"]:
        print(json.dumps(ready()))
    elif len(sys.argv) == 3 and sys.argv[1] == "pack":
        print(pack(sys.argv[2]))
    elif len(sys.argv) == 1:
        collect()
    else:
        raise ValueError("Invalid archival operation")
