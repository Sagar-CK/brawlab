"""Fetch sealed evaluation groups from Boat and verify their contents before installing locally."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

STUDY = "selfplay-transfer-20261204"
VM = "bx_pkjagpxv"
REMOTE = Path("/home/user/brawl-boat") / STUDY


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def sealed():
    return sorted(str(p.parents[2].relative_to(REMOTE)) for p in REMOTE.glob("*/games/final-*/diagnostics/rolling/result.json"))


def emit(group):
    if group not in sealed():
        raise ValueError("Unsealed group")
    files = []
    for f in sorted((REMOTE/group).rglob("*")):
        if f.is_file() and not f.is_symlink() and "policy" not in f.relative_to(REMOTE/group).parts and "interrupted" not in f.parts:
            files.append(f)
    manifest = {str(f.relative_to(REMOTE/group)):sha(f) for f in files}
    payload = (json.dumps(manifest,indent=2)+"\n").encode()
    with tarfile.open(mode="w|",fileobj=sys.stdout.buffer) as tar:
        for f in files:
            tar.add(f,arcname=str(f.relative_to(REMOTE/group)),recursive=False)
        member=tarfile.TarInfo("archive-sha256.json")
        member.size=len(payload)
        tar.addfile(member,io.BytesIO(payload))


def collect():
    local=Path(__file__).resolve().parents[2]/"runs"/STUDY
    local.mkdir(parents=True,exist_ok=True)
    cmd=f"python3 {REMOTE}/collect.py"
    groups=json.loads(subprocess.check_output(["boat","ssh",VM,cmd+" list"]))
    for group in groups:
        target=local/group
        if (target/"archive-sha256.json").exists():
            continue
        target.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            part=Path(temp)/"data"
            part.mkdir()
            with subprocess.Popen(["boat","ssh",VM,cmd+" emit "+group],stdout=subprocess.PIPE) as proc:
                with tarfile.open(fileobj=proc.stdout,mode="r|") as tar:
                    for mem in tar:
                        if not mem.isfile() or Path(mem.name).is_absolute() or ".." in Path(mem.name).parts:
                            raise ValueError("Unexpected archive member")
                        tar.extract(mem,part,filter="data")
                if proc.wait()!=0:
                    raise RuntimeError("Interrupted copy")
            manifest=json.loads((part/"archive-sha256.json").read_text())
            if any(sha(part/name)!=wanted for name,wanted in manifest.items()):
                raise ValueError("Archive SHA mismatch")
            part.rename(target)
            print("Verified",group,flush=True)
    for done in json.loads(subprocess.check_output(["boat","ssh",VM,cmd+" markers"])):
        f=local/done
        f.parent.mkdir(parents=True,exist_ok=True)
        data=subprocess.check_output(["boat","ssh",VM,"cat "+str(REMOTE/done)])
        if f.exists() and f.read_bytes()!=data:
            raise ValueError("Completion receipt changed")
        f.write_bytes(data)


if __name__=="__main__":
    if len(sys.argv)==1:
        collect()
    elif sys.argv[1]=="list":
        print(json.dumps(sealed()))
    elif sys.argv[1]=="markers":
        print(json.dumps([str(p.relative_to(REMOTE)) for p in REMOTE.glob("*/games/complete.json")]))
    elif sys.argv[1]=="emit":
        emit(sys.argv[2])
