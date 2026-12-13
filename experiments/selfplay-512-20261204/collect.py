"""Archive completed training and evaluation groups with streamed SHA verification."""
import fcntl
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
remote_study = Path("/home/user/brawl-boat") / HERE.name
spec = importlib.util.spec_from_file_location("verified_transfer_archive", HERE.parent/"selfplay-transfer-20261204/collect.py")
archive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)
archive.STUDY, archive.REMOTE = HERE.name, remote_study

def sealed():
    groups = []
    for n in range(33,65):
        update = f"update-{n:02d}"
        if (remote_study/update/"complete.json").exists():
            groups.extend((f"train-{n:02d}", update))
    results = remote_study.glob("evaluation/*/games/final-*/diagnostics/rolling/result.json")
    return groups + sorted(str(f.parents[2].relative_to(remote_study)) for f in results)

archive.sealed = sealed

if __name__=="__main__":
    if len(sys.argv)==1:
        dest = HERE.parents[1]/"runs"/HERE.name
        dest.mkdir(parents=True,exist_ok=True)
        with (dest/"collect.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            archive.collect()
    elif sys.argv[1:]==["list"]:
        print(json.dumps(sealed()))
    elif sys.argv[1:]==["markers"]:
        print(json.dumps([str(f.relative_to(remote_study)) for f in remote_study.glob("evaluation/*/games/complete.json")]))
    elif len(sys.argv)==3 and sys.argv[1]=="emit":
        archive.emit(sys.argv[2])
    else:
        raise ValueError("Unknown archive command")
