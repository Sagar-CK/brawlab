"""Copy sealed final-test batches from Boat and verify them against their SHA-256."""
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile

VM = "bx_pkjagpxv"
REMOTE = "/home/user/brawl-boat/final-test-20261130"
LOCAL = Path(__file__).resolve().parents[2] / "runs/final-test-20261130"
BATCH = re.compile(r"block-(?:0[1-9]|10)/(?:imitation|ppo2048)/final-0[1-9]")


def remote(*args):
    data = json.loads(subprocess.check_output(["boat", "exec", VM, "--", *args], timeout=90))
    if not data["success"] or data.get("stdoutTruncated"):
        raise RuntimeError(data.get("stderr") or "Boat command failed or output was truncated")
    return data["stdout"]


def collect(arms=("imitation","ppo2048"), *, scratch_copy=False):
    archives = LOCAL / "archives"
    archives.mkdir(parents=True, exist_ok=True)
    inventory = json.loads(remote("python3", "-c", """
import json, sys
from pathlib import Path
r=Path(sys.argv[1])
s=json.loads((r/'status.json').read_bytes())
groups=sorted(str(p.parents[2].relative_to(r)) for p in r.glob('block-*/*/final-*/diagnostics/rolling/result.json'))
counts={arm:sum(1 for p in r.glob('block-*/'+arm+'/final-*/diagnostics/rolling/*/accepted.json')) for arm in sys.argv[2:]}
print(json.dumps(dict(status=s,counts=counts,groups=groups)))
""", REMOTE, *arms))
    for batch in inventory["groups"]:
        if not BATCH.fullmatch(batch):
            raise ValueError(f"Unexpected group {batch}")
        archive = archives / (batch.replace("/", "_") + ".tar")
        receipt = archive.with_suffix(".json")
        if receipt.is_file() and archive.is_file() and (LOCAL/batch/"diagnostics/rolling/result.json").is_file():
            continue
        meta = json.loads(remote("python3", "-c", """
import hashlib,json,sys,tarfile
from pathlib import Path
root=Path(sys.argv[1]); batch=sys.argv[2]; folder=root/batch
scratch = sys.argv[3] == "scratch"
out = Path("/dev/shm") / (root.name + "-transfer") if scratch else root / "backups"
out.mkdir(mode=0o700, exist_ok=True)
# A collector lock serializes transfers. The sealed fixture directories are the source.
dest = out / ("current.tar" if scratch else batch.replace("/", "_") + ".tar")
if scratch or not dest.exists():
    tmp=dest.with_suffix('.part')
    with tarfile.open(tmp,'w') as tar:
        for p in sorted(folder.rglob('*')):
            if p.is_file() and not p.is_symlink(): tar.add(p,arcname=str(p.relative_to(root)),recursive=False)
    tmp.replace(dest)
with dest.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
print(json.dumps(dict(sha256=digest,bytes=dest.stat().st_size,path=str(dest))))
""", REMOTE, batch, "scratch" if scratch_copy else "persistent"))
        tmp = archive.with_suffix(".part")
        subprocess.run(["boat", "scp", f"{VM}:{meta['path']}", str(tmp)], check=True, timeout=240)
        with tmp.open("rb") as stream:
            if tmp.stat().st_size != meta["bytes"] or hashlib.file_digest(stream, "sha256").hexdigest() != meta["sha256"]:
                raise ValueError(f"Archive checksum mismatch for {batch}")
        with tarfile.open(tmp) as tar:
            if any(not m.isfile() or not m.name.startswith(batch + "/") for m in tar):
                raise ValueError(f"Unexpected member of {batch}")
            tar.extractall(LOCAL, filter="data")
        tmp.replace(archive)
        tmp_receipt = receipt.with_suffix(".tmp")
        tmp_receipt.write_text(json.dumps({k:meta[k] for k in ("sha256","bytes")}, indent=2) + "\n")
        tmp_receipt.replace(receipt)
    (LOCAL / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    print(json.dumps({"counts": inventory["counts"], "phase": inventory["status"]["phase"],
                      "archived_groups":len(inventory["groups"])}, indent=2))


if __name__ == "__main__":
    LOCAL.mkdir(parents=True, exist_ok=True)
    with (LOCAL / "collect.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("The final-test collector is already active")
        collect()
