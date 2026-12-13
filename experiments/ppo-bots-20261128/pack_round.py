import json
from pathlib import Path
import runpy
import sys

import brawl_lab

root = Path(__file__).resolve().parent
brawl_lab.__path__.insert(0, str(root / "modules"))
round_no = int(sys.argv[1])
study = json.loads((root / ("through-4096.json" if round_no > 256 else "through-2048.json" if round_no > 128 else "through-1024.json" if round_no > 32 else "extension.json" if round_no > 4 else "study.json")).read_bytes())
folder = root / f"train-{round_no:02d}"
if json.loads((folder / "schedule.json").read_bytes()) != study["train_rounds"][round_no-1]:
    raise ValueError("unexpected training schedule")
if round_no == 1:
    sha, cp = study["parent_sha256"], root / "parent.pt"
else:
    previous = root / f"round-{round_no-1:02d}"
    sha = json.loads((previous / "complete.json").read_bytes())["checkpoint_sha256"]
    cp = previous / "policy.pt"
pack = runpy.run_path(str(root / "pack.py"))["export"]
print(pack(folder, source=cp, parent_sha=sha, schedule_file=folder / "schedule.json",
           reserved_file=root / "reserved-seeds.json", expected_games=8))
