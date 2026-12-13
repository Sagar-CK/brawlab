"""Archive each completed bank block and verify SHA-256 before local extraction."""
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

VM = "bx_pkjagpxv"
REMOTE = "/home/user/brawl-boat/ppo4096-followup-20261202"
LOCAL = Path(__file__).resolve().parents[2] / "runs/ppo4096-bank-followup-20261202"
BUILD = """
import json, sys, hashlib, tarfile
from pathlib import Path
root=Path(sys.argv[1])
block=sys.argv[2]
directory=root/block/"ppo4096"
if json.loads((directory/"complete.json").read_bytes())["games"]!=70:
    raise ValueError("Block is incomplete")
out=root/"archives"/(block+".tar")
out.parent.mkdir(exist_ok=True)
if not out.exists():
    part=out.with_suffix(".part")
    with tarfile.open(part,"w") as tar:
        for p in sorted(directory.rglob("*")):
            if p.is_file() and not p.is_symlink():
                tar.add(p,arcname=str(p.relative_to(root)),recursive=False)
    part.replace(out)
with out.open("rb") as stream:
    print(hashlib.file_digest(stream,"sha256").hexdigest())
"""


def archive():
    local = LOCAL / "archives"
    local.mkdir(parents=True, exist_ok=True)
    for number in range(1, 11):
        block = f"block-{number:02d}"
        dest = local / f"{block}.tar"
        marker = dest.with_suffix(".sha256")
        if marker.exists() and dest.exists() and (LOCAL/block/"ppo4096/complete.json").exists():
            continue
        result = json.loads(subprocess.check_output(
            ["boat","exec","--timeout","180",VM,"--","python3","-c",BUILD,REMOTE,block], timeout=200))
        if not result["success"] or result["stdoutTruncated"]:
            raise RuntimeError(result["stderr"])
        expected = result["stdout"].strip()
        part = dest.with_suffix(".part")
        subprocess.run(["boat","scp",f"{VM}:{REMOTE}/archives/{dest.name}",str(part)],check=True,timeout=480)
        with part.open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest()!=expected:
                raise ValueError(f"Checksum mismatch: {block}")
        with tarfile.open(part) as tar:
            if any(not m.isfile() or not m.name.startswith(f"{block}/ppo4096/") for m in tar):
                raise ValueError("Invalid archive member")
            tar.extractall(LOCAL, filter="data")
        part.replace(dest)
        marker.write_text(expected+"\n")
        print(f"Archived {number}/10 blocks", flush=True)


if __name__=="__main__":
    LOCAL.mkdir(parents=True,exist_ok=True)
    with (LOCAL/"collect.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        archive()
