#!/bin/zsh
# Evaluate each remaining sweep run against the CPU bots as soon as its training finishes (metrics.json on the volume).
cd "$(dirname "$0")/.."
say() { echo "$(date +%H:%M:%S) $*"; }
for name in v5-768x12 v5-1024x16; do
  until modal volume ls brawl-lab-state /runs/$name 2>/dev/null | grep -q metrics.json; do sleep 120; done
  say "$name trained; evaluating"
  experiments/v5-eval.sh $name
done
say "all evals done"
