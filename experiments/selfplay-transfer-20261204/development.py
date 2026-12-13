"""Score only the frozen self-play endpoint on the archived 70-game development schedule."""
import argparse
import importlib.util
import subprocess

from run import BASE, CHILD, HERE, TASKS, inputs, read, sha

ORIGINAL = BASE / "ppo4096-dev-20261204"
ARM = "development-selfplay"
OUTPUT = HERE / ARM
CONFIG = "55cec966055b624cbe6a455c252c1668f23ee02a3c82c1d46c02aa3d0aef1d9b"
SCHEDULE = "a765c7b504cd6588cf88148132bb1e69efbed073fcec3c97b80aa847502324ad"


def verified_inputs():
    plan = inputs()
    src = ORIGINAL / "evaluate.py"
    if sha(src) != "11afa583d5eed6512de82c522f24794be1040093812dfa63da395f107b52a3cf":
        raise ValueError("Original development evaluator changed")
    spec = importlib.util.spec_from_file_location("original_development", src)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    evaluator, entries = original.verified_inputs()
    parent = read(ORIGINAL / "ppo4096/complete.json")
    if (parent != dict(games=70, checkpoint_sha256=plan["parent"], schedule_sha256=SCHEDULE)
            or read(ORIGINAL / "ppo4096/schedule.json") != entries
            or read(ORIGINAL / "config.json") != dict(schedule_and_config_sha256=CONFIG)):
        raise ValueError("Parent development receipts disagree with the frozen schedule or settings")
    return evaluator, entries, plan


def play():
    evaluator, entries, plan = verified_inputs()
    for task in TASKS:
        suite = task.split("-")[0]
        previous = HERE / task / "games"
        receipt = read(previous / "complete.json")
        expected = plan["suites"][suite]
        expected_hash = plan["parent"] if task.endswith("-ppo4096") else plan["child"]
        if (read(previous / "schedule.json") != expected or receipt !=
                dict(games=len(expected), checkpoint_sha256=expected_hash, schedule_sha256=sha(previous / "schedule.json"))):
            raise ValueError(f"Preceding series is incomplete: {task}")
    if subprocess.check_output(["ip", "route"]).strip() or len(subprocess.check_output(["ip","-o","link"]).splitlines()) != 1:
        raise ValueError("Offline namespace differs")
    OUTPUT.mkdir(exist_ok=True)
    # The scorer checks this digest against its independently constructed lane assignments and game settings.
    evaluator.freeze(OUTPUT / "config.json", read(ORIGINAL / "config.json"))
    folder = OUTPUT / "games"
    if not (folder / "complete.json").exists():
        evaluator.play_fixtures(folder, entries, ARM, str(CHILD), 79574, plan["child"])
    if (read(folder / "complete.json") != dict(games=70, checkpoint_sha256=plan["child"], schedule_sha256=SCHEDULE)
            or read(folder / "schedule.json") != entries):
        raise ValueError("Development completion receipt differs")
    print("Accepted 70 development games with the frozen self-play checkpoint.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        _, checked, plan = verified_inputs()
        print(f"Verified {len(checked)} original entries and both checkpoints.")
    else:
        play()
