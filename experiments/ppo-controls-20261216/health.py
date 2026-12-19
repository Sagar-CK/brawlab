"""Local half-hour check on Boat, including when the workstation is asleep."""
import json
import shutil
import subprocess
import sys
import time

from run import HERE, read, sha, write


def systemctl(*args):
    return subprocess.check_output(["systemctl", "--user", *args], text=True).strip()


def check(arm):
    root = HERE / arm
    unit = f"brawl-controls@{arm}.service"
    state = systemctl("show", unit, "-p", "ActiveState", "--value")
    plan = read(root / "study.json")
    status = read(root / "status.json") if (root / "status.json").exists() else {}
    now = time.time()
    free = round(shutil.disk_usage(root).free / 2**30, 2)
    report = dict(time=now, state=state, free_gib=free, status=status, arm=arm)
    receipts = sorted(root.glob("round-*/complete.json"), key=lambda p: int(p.parent.name[6:]))
    previous = plan["parent_sha256"]
    milestones = []
    for n, path in enumerate(receipts, 1):
        info = read(path)
        if (info["round"] != n or info["arm"] != arm or info["games"] != 8
                or info["parent_sha256"] != previous or not info["optimizer_sha256"]):
            raise RuntimeError(f"checkpoint chain broken at {path}")
        previous = info["checkpoint_sha256"]
        if n * 8 in plan["evaluation_after_games"]:
            if sha(path.parent / "policy.pt") != previous:
                raise RuntimeError(f"retained policy changed at {path}")
            milestones.append(n * 8)
    report.update(games=len(receipts) * 8, checkpoints=milestones, policy_sha256=previous)
    if state == "failed" and free > 26 and not (root / "finished").exists():
        # Only re-arm the restart limit when a documented temporary failure exhausted it.
        lines = subprocess.check_output(["journalctl", "--user", "-u", unit, "-n", "55", "--no-pager"], text=True)
        transient = ("resource floor reached:", "transfer failed for", "Temporary failure in name resolution")
        if any(reason in lines for reason in transient) and systemctl("is-enabled", unit) == "enabled":
            systemctl("reset-failed", unit)
            systemctl("start", "--no-block", unit)
            report["restarted"] = True
    write(root / "health.json", report)
    with (root / "checks.jsonl").open("a") as f:
        f.write(json.dumps(report) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    if sys.argv[1] not in ("A", "B"):
        raise ValueError("unrecognized arm")
    check(sys.argv[1])
