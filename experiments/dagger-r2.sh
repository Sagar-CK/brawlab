#!/bin/zsh
# DAgger round 2 (approved Oct 29, 2026 at 00:55; Modal budget: $80 in total for October, $55.17 metered before this).
# 1. Wait for the labelled collection (runs/dagger/r2: 160 matches against Medium to Chosen, fixed labels
#    --expert-clear 1, native copies E1-E3, seed 102) and convert it.
# 2. Upload it; two matched 500-step fine-tunes of the 29M on Modal, in parallel, each with a hard 20-minute stop, and
#    only if the metered total plus both stops at $6 per H100 hour stays within $80:
#      control-r2: round 1's control data (the Chosen bot's own matches) as the extra share;
#      dagger-r2:  round 2's DAgger data plus the same control data, as the same extra share (0.25), so the two arms
#                  differ only in what that share holds. Both score round 2's DAgger val split ("extra").
#    The baseline is evaluated while they train. Modal apps are stopped and checked afterwards.
# 3. Evaluate on native copies E1-E3, the same schedule and copy count for every model (a match plays differently in
#    another position of a copy's session): 30 matches each against Hard, Extreme and Chosen, seed 0 (the standard
#    evaluation's 10 per level plus 20 more). Baseline, dagger-r2, control-r2, and round 1's control (2,000 steps).
#    Results go to W&B (key arena_native) like round 1's.
cd "$(dirname "$0")/.."
say() { echo "$(date +%H:%M:%S) $*"; }
M=(uv run --quiet modal)
BUDGET=80 CAP_MINUTES=20 RATE=6
caffeinate -is -w $$ &  # the Mac must not sleep before the evaluations finish
metered() { $M billing summary | awk '/Metered Cost/ {print $3}'; }
stop_live() {  # stop any Modal app still running
  for id in $($M app list --json | python3 experiments/modal_live.py); do say "stopping Modal app $id"; $M app stop $id; done
}
evaluate() {  # name checkpoint [manifests for W&B]
  local name=$1 ckpt=$2 out=runs/arena/native-$1; shift 2
  [[ -f $ckpt ]] || { say "$name: no $ckpt, no eval"; return; }
  say "$name: eval -> $out"
  uv run python -m brawl_lab.state_arena $ckpt --prefix E --first 1 --instances 3 --levels 6 7 8 --matches 30 --seed 0 \
    --device mps --out $out $([[ -d $out ]] && echo --resume) > runs/logs/eval-native-$name.log 2>&1 \
    || say "$name: eval failed (runs/logs/eval-native-$name.log)"
  rm -f $out/policy-*.pt
  uv run --quiet python -m brawl_lab.state_wandb $name --report $out/report.json --key arena_native \
    $([[ $# -gt 0 ]] && echo --data $@) > runs/logs/wandb-native-$name.log 2>&1 || say "$name: W&B logging failed"
  python3 -c "import json; r=json.load(open('$out/report.json')); print('$name', {k: v['win_rate'] for k, v in r['by_level'].items()}, 'overall', r['overall']['win_rate'], '-', r['complete'], 'of', r['planned'], 'complete')" \
    || say "$name: no report"
}

while pgrep -f -- '--out runs/dagger/r2$' >/dev/null; do sleep 30; done
[[ -f runs/dagger/r2/report.json ]] || { say "collection wrote no report; stopping"; exit 1; }
say "collection done: $(python3 -c "import json; r=json.load(open('runs/dagger/r2/report.json')); print(r['complete'], 'of', r['planned'], 'complete')")"
uv run python -m brawl_lab.state_dagger runs/dagger/r2 --out data/state/dagger/r2 > runs/logs/dagger-r2-convert.log 2>&1 \
  || { say "conversion failed (runs/logs/dagger-r2-convert.log)"; exit 1; }
say "converted: $(du -sh data/state/dagger/r2 | cut -f1)"

TRAIN=1
$M volume put --force brawl-lab-state data/state/dagger/r2 /dagger/r2 >/dev/null || { say "upload failed"; TRAIN=0; }
for set in r2 r1-control; do
  $M volume ls brawl-lab-state /dagger/$set | grep -q manifest.json || { say "no /dagger/$set/manifest.json on the volume"; TRAIN=0; }
done
m=$(metered)
python3 -c "
import sys
m, worst = float('$m'), 2 * $CAP_MINUTES / 60 * $RATE
print(f'Modal metered so far {m:.2f} USD; worst case for both fine-tunes {worst:.2f}; total {m + worst:.2f} of $BUDGET')
sys.exit(0 if m + worst <= $BUDGET else 1)" || { say "could go over the budget; no fine-tunes"; TRAIN=0; }

if (( TRAIN )); then
  COMMON="--init /vol/runs/v5-512x8/policy-best.pt --extra-val-manifest /vol/dagger/r2/manifest.json --extra-frac 0.25 --steps 500 --lr 1e-4 --warmup 50 --eval-every 100 --ckpt-every 250 --wandb-group dagger"
  say "fine-tunes starting"
  $M run cloud/modal_v5.py --name v5-512x8-dagger-r2 --timeout-minutes $CAP_MINUTES \
    --extra "$COMMON --extra-manifest /vol/dagger/r2/manifest.json /vol/dagger/r1-control/manifest.json" > runs/logs/modal-v5-512x8-dagger-r2.log 2>&1 &
  p1=$!
  sleep 20
  $M run cloud/modal_v5.py --name v5-512x8-control-r2 --timeout-minutes $CAP_MINUTES \
    --extra "$COMMON --extra-manifest /vol/dagger/r1-control/manifest.json" > runs/logs/modal-v5-512x8-control-r2.log 2>&1 &
  p2=$!
fi

evaluate v5-512x8 runs/modal/v5-512x8/policy-best.pt

if (( TRAIN )); then
  wait $p1; s1=$?
  wait $p2; s2=$?
  say "fine-tunes exited: dagger $s1, control $s2"
  sleep 15
  stop_live
  say "Modal apps still running: $($M app list --json | python3 experiments/modal_live.py | wc -l | tr -d ' ')"
  for name in v5-512x8-dagger-r2 v5-512x8-control-r2; do
    mkdir -p runs/modal/$name
    for f in policy.pt policy-best.pt metrics.json ckpt-000250.pt; do
      $M volume get --force brawl-lab-state /runs/$name/$f runs/modal/$name/$f >/dev/null 2>&1 || say "$name: no $f"
    done
  done
  $M billing summary | grep -E 'Metered|Credits|Billed'
fi

evaluate v5-512x8-dagger-r2 runs/modal/v5-512x8-dagger-r2/policy.pt data/state/dagger/r2/manifest.json data/state/dagger/r1-control/manifest.json
evaluate v5-512x8-control-r2 runs/modal/v5-512x8-control-r2/policy.pt data/state/dagger/r1-control/manifest.json
evaluate v5-512x8-control-r1 runs/modal/v5-512x8-control-r1/policy.pt
say "all done"
