#!/bin/zsh
# After the resumed 93M eval finishes: the 15M eval on the Mac GPU. No collection restart (recorder is being extended).
cd "$(dirname "$0")/.."
say() { echo "$(date +%H:%M:%S) $*"; }
while pgrep -qf "brawl_lab.state_arena runs/modal/v4-768x12"; do sleep 30; done
say "93M done; eval v4-384x6 (mps)"
uv run python -m brawl_lab.state_arena runs/modal/v4-384x6-best.pt --levels 3 4 5 6 7 8 --matches 10 --instances 4 --device mps --out runs/arena/eval-v4-384x6 >> runs/arena/logs/eval-v4-384x6.log 2>&1
say "done v4-384x6"
