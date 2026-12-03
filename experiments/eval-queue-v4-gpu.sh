#!/bin/zsh
# Remaining v4 CPU evals with the policy servers on the Mac GPU (93M, then 15M); then collection at full speed.
cd "$(dirname "$0")/.."
say() { echo "$(date +%H:%M:%S) $*"; }
for n in 768x12 384x6; do
  say "eval v4-$n (mps)"
  uv run python -m brawl_lab.state_arena runs/modal/v4-$n-best.pt --levels 3 4 5 6 7 8 --matches 10 --instances 4 --device mps --out runs/arena/eval-v4-$n > runs/arena/logs/eval-v4-$n.log 2>&1
  say "done v4-$n"
done
say "all evals done"
cd data/game-mod && pkill -f "scripts/overnight[.]py"; sleep 2
nohup caffeinate -is python3 scripts/overnight.py --target 8 --max-instances 12 --min-instances 2 --until 23:59 --matches-per-run 2000 --mem-free-low 15 --mem-free-high 35 >> collector-logs/overnight-native.out 2>&1 &
say "collection raised to 8 native copies"
