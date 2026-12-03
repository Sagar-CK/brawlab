#!/bin/zsh
# After experiments/dagger-r1-modal.sh: also evaluate the DAgger arm's step-1000 checkpoint (less overfit on the
# policy-state validation than step 2000), same 60-match schedule on A1-A3, and log it to the same W&B run.
cd "$(dirname "$0")/.."
say() { echo "$(date +%H:%M:%S) $*"; }
while pgrep -f 'dagger-r1-m[o]dal.sh' >/dev/null; do sleep 30; done
name=v5-512x8-dagger-r1
uv run --quiet modal volume get --force brawl-lab-state /runs/$name/ckpt-001000.pt runs/modal/$name/ckpt-001000.pt >/dev/null || { say "no ckpt-001000"; exit 1; }
out=runs/arena/eval-$name-step1000
say "$name step 1000: eval -> $out"
uv run python -m brawl_lab.state_arena runs/modal/$name/ckpt-001000.pt --out $out --instances 3 --device mps \
  $([[ -d $out ]] && echo --resume) > runs/logs/eval-$name-step1000.log 2>&1 || say "eval failed"
rm -f $out/policy-ckpt-001000.pt
uv run --quiet python -m brawl_lab.state_wandb $name --report $out/report.json --key arena_step1000 > runs/logs/wandb-$name-step1000.log 2>&1 || say "W&B logging failed"
python3 -c "import json; r=json.load(open('$out/report.json')); print('$name step 1000', {k: v['win_rate'] for k, v in r['by_level'].items()}, 'overall', r['overall']['win_rate'])"
say "extra eval done"
