"""Evaluate checkpoints on the 700 matched test fixtures."""
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
ARM = {
    "selfplay256": ("ppo4096-followup-20261202/update-32", 79574, "e4f4af25c1a463acb5aaf64f2b35089d563af9e8bb07048b693eca7f6f49ad78"),
    "selfplay512": ("selfplay-512-20261204/update-64", 81212, "07d14370c1b19c5e72335aedd274b5db911fc77d973f68351298300f754c5894"),
    "ppo3072": ("ppo-bots-20261128/round-384", 73074, "c1467c901637a51c072440ac8eff36dd3c31d001d02d649c66b4b283ccd1e1ad"),
}
SCHEDULE = "e1eb62c34c0a7f65ec08023dfa422dc9192bb7d834f5e07ee90514319282ab7c"


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inputs():
    src = BASE / "chosen-followup-20261201/common_evaluation.py"
    if sha(src) != "e4461dde41c7f7a95b1d83babbb4caaacd3b1676cb304eeeab0a09e4812c1a8a":
        raise ValueError("Original evaluator hash mismatch")
    spec = importlib.util.spec_from_file_location("bank_adapter", src)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    original = BASE / "final-test-20261130"
    entries = adapter.schedule(original / "final-bank.json")
    if sha(original/"schedule.json") != SCHEDULE or read(original/"schedule.json") != entries:
        raise ValueError("The original schedule changed")
    bank_seeds = {e["seed"] for e in entries}
    for path, phase in [("ppo-bots-20261128/through-2048.json","train_rounds"),
                        ("ppo-bots-20261128/through-4096.json","train_rounds"),
                        ("ppo4096-followup-20261202/selfplay.json","rounds"),
                        ("selfplay-512-20261204/schedule.json","rounds")]:
        batches = read(BASE/path)[phase]
        if bank_seeds.intersection(e["seed"] for batch in batches for e in batch):
            raise ValueError("A test fixture was used for training")
    for folder, step, digest in ARM.values():
        p = BASE/folder
        receipt = read(p/"complete.json")
        if (receipt["checkpoint_sha256"],receipt["checkpoint_step"],sha(p/"policy.pt")) != (digest,step,digest):
            raise ValueError(f"Wrong checkpoint in {p}")
    return adapter,entries


def main():
    adapter,entries = inputs()
    if sys.argv[1:] == ["check"]:
        print("Verified 700 paired fixture entries and three checkpoint hashes.")
        return
    if len(sys.argv)==3:
        b,arm=int(sys.argv[1]),sys.argv[2]
        if arm not in ARM or not 1 <= b <= 10:
            raise ValueError("Unknown block")
        rel,step,digest=ARM[arm]
        folder=ROOT/f"block-{b:02d}"/arm
        # Original reference includes the lane assignment and engine settings.
        adapter.freeze(folder.parent/"config.json",read(BASE/"final-test-20261130"/folder.parent.name/"config.json"))
        adapter.play_fixtures(folder,entries[(b-1)*70:b*70],arm,str(BASE/rel/"policy.pt"),step,digest)
        return
    if sys.argv[1:]:
        raise ValueError("Unexpected argument")
    for p in [ROOT,BASE/"linux-study/apps",Path.home()/".local/share/brawl-lab/wine"]:
        if subprocess.check_output(["findmnt","-n","-o","FSTYPE","-T",p],text=True).strip()!="ext4":
            raise RuntimeError(f"Waiting for restored disk at {p}")
    # The original evaluator owns the shared benchmark lock for each block.
    with (ROOT/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        completed=dict.fromkeys(ARM,0)
        for block in range(1,11):
            parent=ROOT/f"block-{block:02d}"
            parent.mkdir(exist_ok=True)
            for arm in ARM:
                folder=parent/arm
                if not (folder/"complete.json").is_file():
                    adapter.write(ROOT/"status.json",dict(phase="playing",block=block,arm=arm,completed=completed,time=time.time()))
                    subprocess.run([sys.executable,__file__,str(block),arm],check=True)
                expected=entries[(block-1)*70:block*70]
                if read(folder/"schedule.json")!=expected or read(folder/"complete.json")!=dict(
                        games=70,schedule_sha256=sha(folder/"schedule.json"),checkpoint_sha256=ARM[arm][2]):
                    raise ValueError(f"Invalid sealed block {folder}")
                completed[arm]+=len(expected)
        adapter.write(ROOT/"status.json",dict(phase="complete",completed=completed,time=time.time()))


if __name__=="__main__":
    main()
