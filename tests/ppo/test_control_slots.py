"""Run the control's game launcher against a local stand-in, with no game or network."""
import importlib.util
import os
import runpy
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[2] / "experiments/ppo-controls-20261216"


@pytest.fixture
def runner(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("controls", HERE / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.LAUNCHER = tmp_path / "arena-bin/wine"
    module.LAUNCHER.parent.mkdir()
    shutil.copy2(HERE / "arena-bin/wine", module.LAUNCHER)
    fake = tmp_path / "wine"
    fake.write_text(f"#!{sys.executable}\n" + """
import os, sys, time
from pathlib import Path
assert sys.argv[1:] == ["./Brawlhalla.exe", "-forceoffline"]
assert "BRAWL_GAME_LIMIT" not in os.environ
assert "BRAWL_WATCH_TRAIN_BOOT" not in os.environ
assert os.environ["PATH"] == str(Path.cwd().parent)
with Path("started").open("x") as f:
    f.write(str(time.monotonic_ns()))
while not Path("finish").exists():
    time.sleep(0.02)
Path("ended").write_text(str(time.monotonic_ns()))
sys.exit(int(Path("finish").read_text() or 0))
""")
    fake.chmod(0o755)
    child_env = dict(os.environ, PATH=str(tmp_path))
    child_env.pop("BRAWL_GAME_LIMIT", None)
    monkeypatch.setattr(module.os, "environ", child_env)
    return module


def test_packing_unchanged(runner, tmp_path):
    initial = dict(os.environ)
    runner.limit_games(tmp_path / "A", 1, "pack")
    runner.limit_games(tmp_path / "B", 1, "pack")
    assert initial == os.environ


@pytest.mark.parametrize("arm,action", [("A", "dev"), ("B", "dev"), ("B", "final-08")])
def test_evaluation_retry(runner, tmp_path, arm, action):
    config = tmp_path / arm / "round-512" / action / "config.json"
    config.parent.mkdir(parents=True)
    config.touch()
    runner.limit_games(tmp_path / arm, 512, action)
    assert os.environ["BRAWL_GAME_LIMIT"] == "4"
    assert os.environ["BRAWL_WATCH_TRAIN_BOOT"] == "0"


@pytest.mark.parametrize("case", ["crash", "slow", "recent", "partial", "status", "matches",
                                  "other_lane", "other_log", "already_stopped"])
def test_training_boot_check(runner, tmp_path, case):
    runner.limit_games(tmp_path / "A", 12, "train")
    assert os.environ["BRAWL_WATCH_TRAIN_BOOT"] == "1"
    check = runpy.run_path(str(runner.LAUNCHER))["check_boot"]
    area = tmp_path / "BrawlhallaAirBoat5"
    area.mkdir()
    log = area / "game.log"
    log.write_text("arena slot=1 limit=4 wait=0.00s\n")
    if case != "slow":
        with log.open("a") as f:
            f.write("wine: Unhandled page fault on execute access")
            if case != "partial":
                f.write(" (thread 0af8), starting debugger...\n")
    if case != "recent":
        os.utime(log, (1, 1))
    if case == "status":
        (area / "status.json").touch()
    if case == "matches":
        (area / "matches").mkdir()
    marker = area / "STOP"
    if case == "already_stopped":
        marker.write_text("manual")
    with (tmp_path / "other" if case == "other_log" else log).open("a") as output:
        check(log, output.fileno(), "BrawlhallaAirBoat6" if case == "other_lane" else area.name)
    if case == "crash":
        assert marker.read_text().startswith("Wine page fault")
    elif case == "already_stopped":
        assert marker.read_text() == "manual"
    else:
        assert not marker.exists()


def test_changed_launcher_rejected(runner, tmp_path):
    runner.LAUNCHER.write_text("unexpected")
    with pytest.raises(RuntimeError, match="launcher"):
        runner.limit_games(tmp_path / "A", 1, "train")


def wait_for(predicate):
    deadline = time.monotonic() + 10
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(0.02)


def start(folder):
    folder.mkdir()
    return subprocess.Popen(["wine", "./Brawlhalla.exe", "-forceoffline"], cwd=folder,
                            env=dict(os.environ), start_new_session=True)


def cleanup(processes):
    for proc in processes:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


@pytest.mark.parametrize("arm,action,limit", [
    ("A", "train", 4), ("A", "retry", 4), ("A", "dev", 4), ("A", "final-01", 4),
    ("B", "train", 4), ("B", "retry", 4), ("B", "dev", 4), ("B", "final-08", 4),
])
def test_bounded_launch_and_refill(runner, tmp_path, arm, action, limit):
    if action == "retry":
        previous = tmp_path / arm / "train-12/diagnostics/attempt/progress.jsonl"
        previous.parent.mkdir(parents=True)
        previous.touch()
        action = "train"
    runner.limit_games(tmp_path / arm, 12, action)
    assert os.environ["BRAWL_WATCH_TRAIN_BOOT"] == ("1" if action == "train" else "0")
    folders = [tmp_path / str(i) for i in range(8)]

    def started():
        return [f for f in folders if (f / "started").is_file()]

    processes = []
    try:
        for folder in folders:
            processes.append(start(folder))
        wait_for(lambda: len(started()) >= limit)
        assert len(started()) == limit
        first = started()[0]
        (first / "finish").touch()
        wait_for(lambda: len(started()) >= limit + 1)
        assert len(started()) == limit + 1
        for folder in folders:
            (folder / "finish").touch()
        assert [p.wait(timeout=10) for p in processes] == [0] * 8
        events = sorted((int((f / name).read_text()), delta) for f in folders
                        for name, delta in [("started", 1), ("ended", -1)])
        count = 0
        for _, delta in events:
            count += delta
            assert 0 <= count <= limit
        assert count == 0
    finally:
        cleanup(processes)


def test_offline_only_and_group_cleanup(runner, tmp_path):
    runner.limit_games(tmp_path / "A", 12, "train")
    refused = subprocess.run(["wine", "./Brawlhalla.exe"], env=dict(os.environ),
                             cwd=tmp_path, timeout=5, capture_output=True, check=False)
    assert refused.returncode and not (tmp_path / "started").exists()
    processes = []
    try:
        for i in range(4):
            processes.append(start(tmp_path / str(i)))
        wait_for(lambda: len(list(tmp_path.glob("*/started"))) == 4)
        last = tmp_path / "last"
        processes.append(start(last))
        os.killpg(processes[0].pid, signal.SIGTERM)
        processes[0].wait(timeout=5)
        wait_for(lambda: (last / "started").exists())
        (last / "exit-code").write_text("37")
        (last / "exit-code").rename(last / "finish")
        assert processes[-1].wait(timeout=5) == 37
    finally:
        cleanup(processes)
