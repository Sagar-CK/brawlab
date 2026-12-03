#!/bin/zsh
# Learning curve for the state policy: same model and step budget, different hours of training matches.
cd "$(dirname "$0")/.."
for h in 451 128 32 8 2; do
  if [ $h = 451 ]; then extra=(); else extra=(--train-hours $h); fi
  uv run python -m brawl_lab.state_policy --packed data/packed/v1 "${extra[@]}" --out runs/state-policy-v1-${h}h \
    --steps 20000 --eval-every 2000 --val-windows 50000 > runs/logs/state-policy-v1-${h}h.log 2>&1
done
echo done > runs/logs/curve-v1.done
