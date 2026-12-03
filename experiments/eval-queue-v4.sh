#!/bin/zsh
# CPU evals of the v4 sweep, one after another (the arena copies are shared): 30M, then 93M when Modal has it, then 15M.
cd "$(dirname "$0")/.."
say() { echo "$(date +%H:%M:%S) $*"; }
until [ -f runs/arena/eval-v4-256x4/report.json ]; do sleep 30; done
for n in 512x8 768x12 384x6; do
  if [ $n = 768x12 ]; then
    until modal volume ls brawl-lab-state /runs/v4-768x12 2>/dev/null | grep -q metrics.json; do sleep 60; done
    modal volume get brawl-lab-state /runs/v4-768x12/policy-best.pt runs/modal/v4-768x12-best.pt >/dev/null 2>&1
    modal volume get brawl-lab-state /runs/v4-768x12/metrics.json runs/modal/v4-768x12-metrics.json >/dev/null 2>&1
  fi
  say "eval v4-$n"
  uv run python -m brawl_lab.state_arena runs/modal/v4-$n-best.pt --levels 3 4 5 6 7 8 --matches 10 --instances 4 --out runs/arena/eval-v4-$n > runs/arena/logs/eval-v4-$n.log 2>&1
  say "done v4-$n"
done
say "all evals done"
