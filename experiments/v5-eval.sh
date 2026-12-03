#!/bin/zsh
# After the v5 sweep: download each run's best checkpoint and play 10 matches per bot level (Weak..Chosen) against it
# in arena copies A1-A4 (arena v3 build), the policy on the Mac GPU. Steam must be running.
#   experiments/v5-eval.sh [run names...]     (default: the three sweep runs)
cd "$(dirname "$0")/.."
say() { echo "$(date +%H:%M:%S) $*"; }
pgrep -x steam_osx >/dev/null || { say "Start Steam first"; exit 1; }
runs=(${@:-v5-512x8 v5-768x12 v5-1024x16})
for name in $runs; do
  mkdir -p runs/modal/$name
  modal volume get --force brawl-lab-state /runs/$name/policy-best.pt runs/modal/$name/policy-best.pt >/dev/null || { say "$name: no checkpoint"; continue; }
  modal volume get --force brawl-lab-state /runs/$name/metrics.json runs/modal/$name/metrics.json >/dev/null 2>&1
  out=runs/arena/eval-$name
  say "$name: eval -> $out"
  uv run python -m brawl_lab.state_arena runs/modal/$name/policy-best.pt --out $out --instances 4 --device mps \
    $([[ -d $out ]] && echo --resume) > runs/logs/eval-$name.log 2>&1 || say "$name: eval failed (runs/logs/eval-$name.log)"
  rm -f $out/policy-policy-best.pt  # the snapshot; the original stays in runs/modal/$name
  python3 -c "import json; r=json.load(open('$out/report.json')); print('$name', {k: v for k, v in r.items() if k in ('overall', 'by_level')})" 2>/dev/null
done
