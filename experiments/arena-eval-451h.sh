#!/bin/zsh
# Final 451 h policy (step 20,000, sampling, plays as Chosen) vs every bot level, 10 matches each, then the
# Chosen bot itself on the same schedule as the reference it imitates.
cd "$(dirname "$0")/.."
uv run python -m brawl_lab.state_arena runs/state-policy-v2-451h/policy-best.pt --levels 3 4 5 6 7 8 --matches 10 \
  --out runs/arena/eval-451h-s20k > runs/arena/logs/eval-451h-s20k.log 2>&1
uv run python -m brawl_lab.state_arena --reference --as-level 8 --levels 3 4 5 6 7 8 --matches 10 \
  --out runs/arena/reference-chosen > runs/arena/logs/reference-chosen.log 2>&1
echo done > runs/arena/logs/arena-eval-451h.done
