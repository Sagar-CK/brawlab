"""Copy sealed raw groups and verify their Boat checksums using the original collector."""
import fcntl
import importlib.util
from pathlib import Path
import re

from study import ARM, ROOT

src = ROOT.parent/"final-test-20261130/collect.py"
spec = importlib.util.spec_from_file_location("original_collector",src)
collector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collector)
collector.LOCAL = ROOT.parents[1]/"runs"/ROOT.name
collector.REMOTE = "/home/user/brawl-boat/"+ROOT.name
collector.BATCH = re.compile(r"block-(?:0[1-9]|10)/(?:"+"|".join(ARM)+r")/final-0[1-9]")

if __name__=="__main__":
    collector.LOCAL.mkdir(parents=True,exist_ok=True)
    with (collector.LOCAL/"collect.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        collector.collect(ARM, scratch_copy=True)
