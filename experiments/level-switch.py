"""Once the collector dataset passes 3,000 h, collect only Hard, Extreme and Chosen (levels 6-8) on both sides.

The supervisor (overnight.py) writes each copy's autoplay.json from the shared one at every launch, so: edit the shared
config, then stop the running copies one by one (STOP file: each exits cleanly) and let the supervisor relaunch them.
"""
import json, time, subprocess
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "data/state/collector-v3-manifest.json"
STATE = Path.home() / "BrawlLabState"
SHARED = STATE / "autoplay.json"

def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)

while True:
    try:
        hours = sum(json.loads(MANIFEST.read_text())["summary"]["hours"].values())
    except (OSError, ValueError, KeyError):
        hours = 0
    if hours >= 3000:
        break
    time.sleep(60)
cfg = json.loads(SHARED.read_text())
cfg["difficulty"] = [[6, 7, 8], [6, 7, 8]]
SHARED.write_text(json.dumps(cfg))
log(f"dataset at {hours:.0f} h: shared config now Hard/Extreme/Chosen only")
for d in sorted(STATE.glob("collector/BrawlhallaAirC*")):
    i = d.name.removeprefix("BrawlhallaAirC")
    running = subprocess.run(["pgrep", "-f", f"collector-apps/BrawlhallaC{i}.app/"], capture_output=True).stdout.strip()
    if running:
        (d / "STOP").touch()
        log(f"C{i} stopped; the supervisor relaunches it with the new levels")
        time.sleep(30)
log("switch done")
