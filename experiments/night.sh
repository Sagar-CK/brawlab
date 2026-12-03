#!/bin/zsh
# Round 5, overnight Oct 30-31, 2026 (the user is out, laptop on; "dw abt cost, just improve"; Ramp card has $73 left;
# guard: metered + worst case <= $120). Runs beside experiments/c1k-sweep.sh, which uses copies E1-E3:
# 1. When the 8,000-step fine-tune (v5-512x8-c1k-8000, launched by hand at 17:27) and the seed-302 collection on
#    E4-E6 (runs/dagger/control-2k-b) are done: evaluate its final weights and its step-4,000 checkpoint on E4-E6
#    (copies get schedule entries by position, so E4-E6 with --first 4 play the round 2 schedule exactly as E1-E3).
# 2. Convert and upload control-2k-b.
# 3. When c1k-sweep.sh is done (its seed-301 collection uploaded as /dagger/control-2k): train on all of the bot's own
#    matches (r1-control 160 + control-1k 999 + control-2k + control-2k-b, about 5,160), from the 29M for 8,000 steps
#    at extra-frac 0.25 and 0.5, and from the 90M for 4,000 steps at 0.25. Evaluate each on E1-E3, then compare all.
cd "$(dirname "$0")/.."
setopt nullglob
say() { echo "$(date +%H:%M:%S) $*"; }
M=(uv run --quiet modal)
BUDGET=120 RATE=6
caffeinate -is -w $$ &
metered() { $M billing summary | awk '/Metered Cost/ {print $3}'; }
live() { $M app list --json | python3 experiments/modal_live.py; }
stop_live() { for id in $(live); do say "stopping Modal app $id"; $M app stop $id; done; }
evaluate() {  # name checkpoint wandb-run key first [state_arena options]
  local name=$1 ckpt=$2 run=$3 key=$4 first=$5 out=runs/arena/native-$1; shift 5
  [[ -f $ckpt ]] || { say "$name: no $ckpt, no eval"; return; }
  say "$name: eval on E$first-E$((first + 2)) -> $out"
  uv run python -m brawl_lab.state_arena $ckpt --prefix E --first $first --instances 3 --seed 0 --device mps --out $out \
    --levels 6 7 8 --matches 30 $@ $([[ -d $out ]] && echo --resume) > runs/logs/eval-native-$name.log 2>&1 \
    || say "$name: eval failed (runs/logs/eval-native-$name.log)"
  rm -f $out/policy-*.pt
  uv run --quiet python -m brawl_lab.state_wandb $run --report $out/report.json --key $key > runs/logs/wandb-native-$name.log 2>&1 \
    || say "$name: W&B logging failed"
  python3 -c "import json; r=json.load(open('$out/report.json')); print('$name', {k: f\"{v['wins']} of {v['matches']}\" for k, v in r['by_level'].items()}, '-', r['complete'], 'of', r['planned'], 'complete')" \
    || say "$name: no report"
}

# 1. the 8,000-step run
while pgrep -f -- "--name v5-512x8-c1k-8000" >/dev/null; do sleep 30; done
say "c1k-8000 exited: $(tail -2 runs/logs/modal-v5-512x8-c1k-8000.log | tr '\n' ' ' | cut -c1-120)"
mkdir -p runs/modal/v5-512x8-c1k-8000
for f in policy.pt metrics.json ckpt-004000.pt; do
  $M volume get --force brawl-lab-state /runs/v5-512x8-c1k-8000/$f runs/modal/v5-512x8-c1k-8000/$f >/dev/null 2>&1 || say "c1k-8000: no $f"
done
while pgrep -f -- "--out runs/dagger/control-2k-b" >/dev/null; do sleep 30; done
say "collection control-2k-b done: $(python3 -c "import json; print(json.load(open('runs/dagger/control-2k-b/report.json'))['complete'])" 2>/dev/null) of 2001"
evaluate v5-512x8-c1k-8000 runs/modal/v5-512x8-c1k-8000/policy.pt v5-512x8-c1k-8000 arena_native 4
evaluate v5-512x8-c1k-8000-step4000 runs/modal/v5-512x8-c1k-8000/ckpt-004000.pt v5-512x8-c1k-8000 arena_native_step4000 4

# 2. convert, upload control-2k-b
uv run python -m brawl_lab.state_dagger runs/dagger/control-2k-b --out data/state/dagger/control-2k-b \
  > runs/logs/control-2k-b-convert.log 2>&1 && say "converted control-2k-b: $(du -sh data/state/dagger/control-2k-b | cut -f1)" \
  || say "control-2k-b conversion failed"
$M volume put --force brawl-lab-state data/state/dagger/control-2k-b /dagger/control-2k-b >/dev/null && say "uploaded /dagger/control-2k-b" \
  || say "control-2k-b upload failed"

# 3. all the bot's matches
while pgrep -f "c1k-sweep.sh" >/dev/null; do sleep 30; done
say "c1k-sweep.sh done"
SETS=()
for set in r1-control control-1k control-2k control-2k-b; do
  $M volume ls brawl-lab-state /dagger/$set 2>/dev/null | grep -q manifest.json && SETS+=(/vol/dagger/$set/manifest.json) || say "no /dagger/$set on the volume; left out"
done
say "training sets: ${SETS[*]}"
stop_live
m=$(metered)
TRAIN=1
python3 -c "
import sys
m, worst = float('$m'), (45 + 45 + 45) / 60 * $RATE
print(f'Modal metered so far {m:.2f} USD; worst case for round 5 {worst:.2f}; total {m + worst:.2f} of $BUDGET')
sys.exit(0 if m + worst <= $BUDGET else 1)" || { say "could go over the budget; no round 5"; TRAIN=0; }
if (( TRAIN && ${#SETS} >= 3 )); then
  DATA="--extra-manifest ${SETS[*]} --extra-val-manifest /vol/dagger/control-1k/manifest.json --lr 1e-4 --warmup 50 --wandb-group control-all"
  say "round 5 fine-tunes starting"
  $M run cloud/modal_v5.py --name v5-512x8-all-8000 --timeout-minutes 45 \
    --extra "--init /vol/runs/v5-512x8/policy-best.pt $DATA --extra-frac 0.25 --steps 8000 --eval-every 1000 --ckpt-every 4000" \
    > runs/logs/modal-v5-512x8-all-8000.log 2>&1 &
  p1=$!; sleep 20
  $M run cloud/modal_v5.py --name v5-512x8-all-8000-f50 --timeout-minutes 45 \
    --extra "--init /vol/runs/v5-512x8/policy-best.pt $DATA --extra-frac 0.5 --steps 8000 --eval-every 1000 --ckpt-every 4000" \
    > runs/logs/modal-v5-512x8-all-8000-f50.log 2>&1 &
  p2=$!; sleep 20
  $M run cloud/modal_v5.py --name v5-768x12-all-4000 --timeout-minutes 45 \
    --extra "--init /vol/runs/v5-768x12/policy-best.pt $DATA --extra-frac 0.25 --steps 4000 --eval-every 500 --ckpt-every 2000" \
    > runs/logs/modal-v5-768x12-all-4000.log 2>&1 &
  p3=$!
  wait $p1; s1=$?; wait $p2; s2=$?; wait $p3; s3=$?
  say "round 5 exited: all-8000 $s1, all-8000-f50 $s2, 90m-all-4000 $s3"
  sleep 15; stop_live
  say "Modal apps still running: $(live | wc -l | tr -d ' ')"
  for name in v5-512x8-all-8000 v5-512x8-all-8000-f50 v5-768x12-all-4000; do
    mkdir -p runs/modal/$name
    for f in policy.pt metrics.json; do
      $M volume get --force brawl-lab-state /runs/$name/$f runs/modal/$name/$f >/dev/null 2>&1 || say "$name: no $f"
    done
  done
  $M billing summary | grep -E 'Metered|Credits|Billed'
  for name in v5-512x8-all-8000 v5-512x8-all-8000-f50 v5-768x12-all-4000; do
    evaluate $name runs/modal/$name/policy.pt $name arena_native 1
  done
fi

uv run --quiet python analysis/compare_r2.py baseline=runs/arena/native-v5-512x8 \
  control-r2=runs/arena/native-v5-512x8-control-r2 c1k-2000=runs/arena/native-v5-512x8-c1k-2000 \
  c1k-4000=runs/arena/native-v5-512x8-c1k-4000 c1k-4000-f50=runs/arena/native-v5-512x8-c1k-4000-f50 \
  90m-c1k-2000=runs/arena/native-v5-768x12-c1k-2000 c1k-8000=runs/arena/native-v5-512x8-c1k-8000 \
  c1k-8000@4000=runs/arena/native-v5-512x8-c1k-8000-step4000 all-8000=runs/arena/native-v5-512x8-all-8000 \
  all-8000-f50=runs/arena/native-v5-512x8-all-8000-f50 90m-all-4000=runs/arena/native-v5-768x12-all-4000 \
  > runs/logs/night-compare.txt 2>&1
cat runs/logs/night-compare.txt
say "all done"
