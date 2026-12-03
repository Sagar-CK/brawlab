#!/bin/zsh
# More control data (approved Oct 29, 2026 at 23:35; Modal budget: $80 in total for October, $55.53 metered before this).
# Round 2 showed every fine-tune gaining about the same over the baseline, the DAgger labels adding nothing; the
# 500-step control (160 of the Chosen bot's own matches) won most. This tests more of that data and longer training,
# and whether a restart of training alone (no arena data) gives the gain.
# 1. Collect: the Chosen bot itself (--reference, no policy) against Hard, Extreme and Chosen, 333 matches each, seed
#    300 (no match seed shared with the evaluation's seed 0 or with r1/r1b/r2), native copies E1-E6 (the user is away).
# 2. Convert (10% val split by match seed) and upload to /dagger/control-1k.
# 3. Three fine-tunes of the 29M on Modal in parallel, each with a hard stop, and only if the metered total plus all
#    three stops at $6 per H100 hour stays within $80:
#      c1k-500:  control-1k + r1-control as the extra share (0.25), 500 steps (control-r2's recipe, 7x the data)
#      c1k-2000: the same, 2,000 steps (checkpoint at 1,000 too)
#      base-500: no arena data, 500 steps (does any restart of training give the gain?)
#    All score control-1k's val split ("extra").
# 4. Evaluate on E1-E3 exactly as round 2 (3 copies, 30 matches each against Hard, Extreme and Chosen, seed 0), so the
#    baseline and control-r2 evaluations from round 2 compare match for match. W&B key arena_native.
cd "$(dirname "$0")/.."
setopt nullglob
say() { echo "$(date +%H:%M:%S) $*"; }
M=(uv run --quiet modal)
BUDGET=80 RATE=6 CAP_A=20 CAP_B=30 CAP_C=20
caffeinate -is -w $$ &  # the Mac must not sleep before the evaluations finish
metered() { $M billing summary | awk '/Metered Cost/ {print $3}'; }
live() { $M app list --json | python3 experiments/modal_live.py; }
stop_live() {  # stop any Modal app still running
  for id in $(live); do say "stopping Modal app $id"; $M app stop $id; done
}
evaluate() {  # name checkpoint wandb-key [manifests for W&B]
  local name=$1 ckpt=$2 key=$3 out=runs/arena/native-$1; shift 3
  [[ -f $ckpt ]] || { say "$name: no $ckpt, no eval"; return; }
  say "$name: eval -> $out"
  uv run python -m brawl_lab.state_arena $ckpt --prefix E --first 1 --instances 3 --levels 6 7 8 --matches 30 --seed 0 \
    --device mps --out $out $([[ -d $out ]] && echo --resume) > runs/logs/eval-native-$name.log 2>&1 \
    || say "$name: eval failed (runs/logs/eval-native-$name.log)"
  rm -f $out/policy-*.pt
  uv run --quiet python -m brawl_lab.state_wandb ${name%-step1000} --report $out/report.json --key $key \
    $([[ $# -gt 0 ]] && echo --data $@) > runs/logs/wandb-native-$name.log 2>&1 || say "$name: W&B logging failed"
  python3 -c "import json; r=json.load(open('$out/report.json')); print('$name', {k: v['win_rate'] for k, v in r['by_level'].items()}, '-', r['complete'], 'of', r['planned'], 'complete')" \
    || say "$name: no report"
}

# 1. collect
say "collection starting"
uv run python -m brawl_lab.state_arena --reference --prefix E --first 1 --instances 6 --as-level 8 --levels 6 7 8 \
  --matches 333 --seed 300 --out runs/dagger/control-1k $([[ -d runs/dagger/control-1k ]] && echo --resume) \
  > runs/dagger/control-1k.log 2>&1 || say "collection exited with an error (runs/dagger/control-1k.log)"
[[ -f runs/dagger/control-1k/report.json ]] || { say "collection wrote no report; stopping"; exit 1; }
n=$(python3 -c "import json; print(json.load(open('runs/dagger/control-1k/report.json'))['complete'])")
say "collection done: $n of 999 complete"
(( n >= 500 )) || { say "too few matches; stopping"; exit 1; }

# 2. convert, upload
uv run python -m brawl_lab.state_dagger runs/dagger/control-1k --out data/state/dagger/control-1k \
  > runs/logs/control-1k-convert.log 2>&1 || { say "conversion failed (runs/logs/control-1k-convert.log)"; exit 1; }
say "converted: $(du -sh data/state/dagger/control-1k | cut -f1)"
TRAIN=1
$M volume put --force brawl-lab-state data/state/dagger/control-1k /dagger/control-1k >/dev/null || { say "upload failed"; TRAIN=0; }
for set in control-1k r1-control; do
  $M volume ls brawl-lab-state /dagger/$set | grep -q manifest.json || { say "no /dagger/$set/manifest.json on the volume"; TRAIN=0; }
done

# 3. fine-tunes, within the budget
stop_live
[[ -z $(live) ]] || { say "Modal apps still running before launch; no fine-tunes"; TRAIN=0; }
m=$(metered)
python3 -c "
import sys
m, worst = float('$m'), ($CAP_A + $CAP_B + $CAP_C) / 60 * $RATE
print(f'Modal metered so far {m:.2f} USD; worst case for the three fine-tunes {worst:.2f}; total {m + worst:.2f} of $BUDGET')
sys.exit(0 if m + worst <= $BUDGET else 1)" || { say "could go over the budget; no fine-tunes"; TRAIN=0; }

if (( TRAIN )); then
  COMMON="--init /vol/runs/v5-512x8/policy-best.pt --extra-val-manifest /vol/dagger/control-1k/manifest.json --lr 1e-4 --warmup 50 --wandb-group control-1k"
  EXTRA="--extra-manifest /vol/dagger/control-1k/manifest.json /vol/dagger/r1-control/manifest.json --extra-frac 0.25"
  say "fine-tunes starting"
  $M run cloud/modal_v5.py --name v5-512x8-c1k-500 --timeout-minutes $CAP_A \
    --extra "$COMMON $EXTRA --steps 500 --eval-every 100 --ckpt-every 500" > runs/logs/modal-v5-512x8-c1k-500.log 2>&1 &
  p1=$!
  sleep 20
  $M run cloud/modal_v5.py --name v5-512x8-c1k-2000 --timeout-minutes $CAP_B \
    --extra "$COMMON $EXTRA --steps 2000 --eval-every 250 --ckpt-every 1000" > runs/logs/modal-v5-512x8-c1k-2000.log 2>&1 &
  p2=$!
  sleep 20
  $M run cloud/modal_v5.py --name v5-512x8-base-500 --timeout-minutes $CAP_C \
    --extra "$COMMON --steps 500 --eval-every 100 --ckpt-every 500" > runs/logs/modal-v5-512x8-base-500.log 2>&1 &
  p3=$!
  wait $p1; s1=$?
  wait $p2; s2=$?
  wait $p3; s3=$?
  say "fine-tunes exited: c1k-500 $s1, c1k-2000 $s2, base-500 $s3"
  sleep 15
  stop_live
  say "Modal apps still running: $(live | wc -l | tr -d ' ')"
  for name in v5-512x8-c1k-500 v5-512x8-c1k-2000 v5-512x8-base-500; do
    mkdir -p runs/modal/$name
    for f in policy.pt metrics.json $([[ $name == *2000 ]] && echo ckpt-001000.pt); do
      $M volume get --force brawl-lab-state /runs/$name/$f runs/modal/$name/$f >/dev/null 2>&1 || say "$name: no $f"
    done
  done
  $M billing summary | grep -E 'Metered|Credits|Billed'
fi

# 4. evaluations (round 2's baseline and control-r2 evaluations are reused)
C1K=data/state/dagger/control-1k/manifest.json
R1C=data/state/dagger/r1-control/manifest.json
evaluate v5-512x8-c1k-500 runs/modal/v5-512x8-c1k-500/policy.pt arena_native $C1K $R1C
evaluate v5-512x8-c1k-2000 runs/modal/v5-512x8-c1k-2000/policy.pt arena_native $C1K $R1C
evaluate v5-512x8-base-500 runs/modal/v5-512x8-base-500/policy.pt arena_native
evaluate v5-512x8-c1k-2000-step1000 runs/modal/v5-512x8-c1k-2000/ckpt-001000.pt arena_native_step1000
uv run --quiet python analysis/compare_r2.py baseline=runs/arena/native-v5-512x8 \
  control-r2=runs/arena/native-v5-512x8-control-r2 c1k-500=runs/arena/native-v5-512x8-c1k-500 \
  c1k-2000=runs/arena/native-v5-512x8-c1k-2000 c1k-2000@1000=runs/arena/native-v5-512x8-c1k-2000-step1000 \
  base-500=runs/arena/native-v5-512x8-base-500 > runs/logs/control-1k-compare.txt 2>&1
cat runs/logs/control-1k-compare.txt
say "all done"
