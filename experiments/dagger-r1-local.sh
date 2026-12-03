#!/bin/zsh
# DAgger round 1, local part: after the labelled collection (runs/dagger/r1 + r1b) finishes, play the matched control
# (the Chosen bot itself on the same 160 schedule entries, native copies E1-E3, no policy) and convert both sets.
cd "$(dirname "$0")/.."
say() { echo "$(date +%H:%M:%S) $*"; }
while pgrep -f 'state_arena .*--out runs/dagger/r1b' >/dev/null; do sleep 20; done
say "labelled collection done"
uv run python -m brawl_lab.state_arena --reference --prefix E --first 1 --instances 3 --as-level 8 \
  --schedule-file runs/dagger/r1/schedule.json --out runs/dagger/r1-control > runs/dagger/r1-control.log 2>&1
say "control done: $(ls runs/dagger/r1-control/matches/*.json 2>/dev/null | wc -l) matches"
uv run python -m brawl_lab.state_dagger runs/dagger/r1 runs/dagger/r1b --out data/state/dagger/r1
uv run python -m brawl_lab.state_dagger runs/dagger/r1-control --out data/state/dagger/r1-control
du -sh data/state/dagger/r1 data/state/dagger/r1-control
say "converted"
