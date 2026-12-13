"""Archive sealed continuation batches and Chosen fixtures from the existing Boat VM."""
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile

VM = "bx_pkjagpxv"
TRAIN = "ppo-bots-20261128"
CHOSEN = "chosen-followup-20261201"
BOAT = Path("/home/user/brawl-boat")


def batches():
    for number in range(257, 513):
        yield TRAIN, f"train-{number}", f"round-{number}/complete.json"
    for arm in ("ppo2048", "ppo4096"):
        for group in range(1, 14):
            folder = f"{arm}/final-{group:02d}"
            yield CHOSEN, folder, f"{folder}/diagnostics/rolling/result.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pack(study, batch, marker):
    root = BOAT / study
    folder = root / batch
    [result] = folder.glob("diagnostics/*/result.json")
    rows = json.loads(result.read_bytes())["matches"]
    schedule = json.loads((folder / "schedule.json").read_bytes())
    key = lambda row: (row["setup_id"], row["policy_slot"])
    if len(rows) != len(schedule) or len(set(map(key, rows))) != len(rows) or set(map(key, rows)) != set(map(key, schedule)):
        raise ValueError(f"Unmatched fixtures in {batch}")
    files = {root / marker, folder / "schedule.json"}
    files.update(result.parent.rglob("*"))
    files.update(folder.glob("*-*.json"))
    if study == TRAIN:
        manifest = folder / "rollouts/manifest.json"
        if json.loads((root / marker).read_bytes())["manifest_sha256"] != digest(manifest):
            raise ValueError(f"Rollout manifest differs in {batch}")
        files.update(manifest.parent.iterdir())
    archive = root / "backups" / (batch.replace("/", "_") + ".tar")
    archive.parent.mkdir(exist_ok=True)
    if not archive.exists():
        part = archive.with_suffix(".part")
        with tarfile.open(part, "w") as handle:
            for path in sorted(files):
                if path.is_file() and not path.is_symlink():
                    handle.add(path, arcname=str(path.relative_to(root)), recursive=False)
        part.replace(archive)
    return dict(sha256=digest(archive), size=archive.stat().st_size, records=len(rows))


def remote(*args):
    source = Path(__file__).read_text()
    command = ["boat", "exec", VM, "--", "python3", "-c", source, *args]
    data = json.loads(subprocess.check_output(command, timeout=180))
    if not data["success"] or data.get("stdoutTruncated"):
        raise RuntimeError(data.get("stderr") or "Incomplete Boat response")
    return json.loads(data["stdout"])


def collect():
    local = Path(__file__).resolve().parents[2] / "runs"
    lockdir = local / CHOSEN
    lockdir.mkdir(parents=True, exist_ok=True)
    with (lockdir / "archive.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ready = remote("inventory")
        allowed = set(batches())
        for study, batch, marker in ready:
            if (study, batch, marker) not in allowed:
                raise ValueError(f"Unknown archive {batch}")
            archives = local / study / "archives"
            archives.mkdir(parents=True, exist_ok=True)
            archive = archives / (batch.replace("/", "_") + ".tar")
            receipt = archive.with_suffix(".json")
            if archive.exists() and receipt.exists() and (local / study / marker).exists():
                continue
            info = remote("pack", study, batch, marker)
            source = BOAT / study / "backups" / archive.name
            part = archive.with_suffix(".part")
            subprocess.run(["boat", "scp", f"{VM}:{source}", str(part)], check=True, timeout=300)
            if part.stat().st_size != info["size"] or digest(part) != info["sha256"]:
                raise ValueError(f"Transfer checksum differs in {batch}")
            with tarfile.open(part) as handle:
                for item in handle:
                    path = Path(item.name)
                    if (not item.isfile() or path.is_absolute() or ".." in path.parts
                            or not (path.is_relative_to(batch) or item.name == marker)):
                        raise ValueError(f"Unexpected archive member {item.name}")
                handle.extractall(local / study, filter="data")
            part.replace(archive)
            temp = receipt.with_suffix(".tmp")
            temp.write_text(json.dumps(info, indent=2) + "\n")
            temp.replace(receipt)
            print(f"Verified {study}/{batch} ({info['records']} games)", flush=True)
        print(f"{len(ready)} sealed batches archived")


if __name__ == "__main__":
    if sys.argv[1:] == ["inventory"]:
        print(json.dumps([b for b in batches() if (BOAT / b[0] / b[2]).is_file()]))
    elif len(sys.argv) == 5 and sys.argv[1] == "pack" and tuple(sys.argv[2:]) in set(batches()):
        print(json.dumps(pack(*sys.argv[2:])))
    elif len(sys.argv) == 1:
        collect()
    else:
        raise SystemExit("Invalid command")
