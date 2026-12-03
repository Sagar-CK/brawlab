#!/bin/zsh
# Round 4 (Oct 30, 2026, 17:30; the user: "we can train more rn! dw abt cost! just improve"; Modal bills to the Ramp
# card, $73 left this cycle; $56.33 metered before this). The user is on the laptop: at most 3 game copies at a time.
# Control-1k showed more of the Chosen bot's own matches and more steps both help (best: 1,160 matches, 2,000 steps).
# 1. Modal, in parallel, each with a hard stop, only if metered + all stops at $6/h stays within $120:
#      c1k-4000:      29M, 4,000 steps, extra-frac 0.25         (longer)
#      c1k-4000-f50:  29M, 4,000 steps, extra-frac 0.5          (longer, more weight on the bot's matches)
#      90m-c1k-2000:  the 90M (v5-768x12), 2,000 steps, 0.25   (size, with the bot's matches)
#    Meanwhile on the laptop: the best model so far (c1k-2000) against Weak, Easy and Medium, 10 each (scorecard).
# 2. Evaluate the three on the round 2 schedule (E1-E3, 30 each against Hard, Extreme, Chosen, seed 0).
# 3. Collect 2,000 more of the Chosen bot's matches (seed 301, Hard/Extreme/Chosen, E1-E3) and convert/upload them as
#    /dagger/control-2k, for a longer run on 3,160 matches.
cd "$(dirname "$0")/.."
setopt nullglob
say() { echo "$(date +%H:%M:%S) $*"; }
M=(uv run --quiet modal)
BUDGET=120 RATE=6 CAP=30
caffeinate -is -w $$ &
metered() { $M billing summary | awk '/Metered Cost/ {print $3}'; }
live() { $M app list --json | python3 experiments/modal_live.py; }
stop_live() { for id in $(live); do say "stopping Modal app $id"; $M app stop $id; done; }
evaluate() {  # name checkpoint wandb-run key [state_arena options]
  local name=$1 ckpt=$2 run=$3 key=$4 out=runs/arena/native-$1; shift 4
  [[ -f $ckpt ]] || { say "$name: no $ckpt, no eval"; return; }
  say "$name: eval -> $out"
  uv run python -m brawl_lab.state_arena $ckpt --prefix E --first 1 --instances 3 --seed 0 --device mps --out $out \
    $@ $([[ -d $out ]] && echo --resume) > runs/logs/eval-native-$name.log 2>&1 || say "$name: eval failed (runs/logs/eval-native-$name.log)"
  rm -f $out/policy-*.pt
  uv run --quiet python -m brawl_lab.state_wandb $run --report $out/report.json --key $key > runs/logs/wandb-native-$name.log 2>&1 \
    || say "$name: W&B logging failed"
  python3 -c "import json; r=json.load(open('$out/report.json')); print('$name', {k: f\"{v['wins']} of {v['matches']}\" for k, v in r['by_level'].items()}, '-', r['complete'], 'of', r['planned'], 'complete')" \
    || say "$name: no report"
}

# 1. fine-tunes
TRAIN=1
stop_live
m=$(metered)
python3 -c "
import sys
m, worst = float('$m'), 3 * $CAP / 60 * $RATE
print(f'Modal metered so far {m:.2f} USD; worst case for the three fine-tunes {worst:.2f}; total {m + worst:.2f} of $BUDGET')
sys.exit(0 if m + worst <= $BUDGET else 1)" || { say "could go over the budget; no fine-tunes"; TRAIN=0; }
DATA="--extra-manifest /vol/dagger/control-1k/manifest.json /vol/dagger/r1-control/manifest.json --extra-val-manifest /vol/dagger/control-1k/manifest.json --lr 1e-4 --warmup 50 --wandb-group control-1k"
if (( TRAIN )); then
  say "fine-tunes starting"
  $M run cloud/modal_v5.py --name v5-512x8-c1k-4000 --timeout-minutes $CAP \
    --extra "--init /vol/runs/v5-512x8/policy-best.pt $DATA --extra-frac 0.25 --steps 4000 --eval-every 500 --ckpt-every 2000" \
    > runs/logs/modal-v5-512x8-c1k-4000.log 2>&1 &
  p1=$!; sleep 20
  $M run cloud/modal_v5.py --name v5-512x8-c1k-4000-f50 --timeout-minutes $CAP \
    --extra "--init /vol/runs/v5-512x8/policy-best.pt $DATA --extra-frac 0.5 --steps 4000 --eval-every 500 --ckpt-every 2000" \
    > runs/logs/modal-v5-512x8-c1k-4000-f50.log 2>&1 &
  p2=$!; sleep 20
  $M run cloud/modal_v5.py --name v5-768x12-c1k-2000 --timeout-minutes $CAP \
    --extra "--init /vol/runs/v5-768x12/policy-best.pt $DATA --extra-frac 0.25 --steps 2000 --eval-every 250 --ckpt-every 1000" \
    > runs/logs/modal-v5-768x12-c1k-2000.log 2>&1 &
  p3=$!
fi

# scorecard of the best model so far, while they train
evaluate v5-512x8-c1k-2000-low runs/modal/v5-512x8-c1k-2000/policy.pt v5-512x8-c1k-2000 arena_native_low --levels 3 4 5 --matches 10

if (( TRAIN )); then
  wait $p1; s1=$?; wait $p2; s2=$?; wait $p3; s3=$?
  say "fine-tunes exited: c1k-4000 $s1, c1k-4000-f50 $s2, 90m-c1k-2000 $s3"
  sleep 15; stop_live
  say "Modal apps still running: $(live | wc -l | tr -d ' ')"
  for name in v5-512x8-c1k-4000 v5-512x8-c1k-4000-f50 v5-768x12-c1k-2000; do
    mkdir -p runs/modal/$name
    for f in policy.pt metrics.json; do
      $M volume get --force brawl-lab-state /runs/$name/$f runs/modal/$name/$f >/dev/null 2>&1 || say "$name: no $f"
    done
  done
  $M billing summary | grep -E 'Metered|Credits|Billed'
fi

# 2. evaluations, Hard and above, the round 2 schedule
for name in v5-512x8-c1k-4000 v5-512x8-c1k-4000-f50 v5-768x12-c1k-2000; do
  evaluate $name runs/modal/$name/policy.pt $name arena_native --levels 6 7 8 --matches 30
done
uv run --quiet python analysis/compare_r2.py baseline=runs/arena/native-v5-512x8 \
  c1k-2000=runs/arena/native-v5-512x8-c1k-2000 c1k-4000=runs/arena/native-v5-512x8-c1k-4000 \
  c1k-4000-f50=runs/arena/native-v5-512x8-c1k-4000-f50 90m-c1k-2000=runs/arena/native-v5-768x12-c1k-2000 \
  > runs/logs/c1k-sweep-compare.txt 2>&1
cat runs/logs/c1k-sweep-compare.txt
say "evals done"

# 3. more of the bot's own matches
say "collection starting"
uv run python -m brawl_lab.state_arena --reference --prefix E --first 1 --instances 3 --as-level 8 --levels 6 7 8 \
  --matches 667 --seed 301 --out runs/dagger/control-2k $([[ -d runs/dagger/control-2k ]] && echo --resume) \
  > runs/dagger/control-2k.log 2>&1 || say "collection exited with an error (runs/dagger/control-2k.log)"
n=$(python3 -c "import json; print(json.load(open('runs/dagger/control-2k/report.json'))['complete'])" 2>/dev/null || echo 0)
say "collection done: $n of 2001 complete"
if (( n >= 1000 )); then
  uv run python -m brawl_lab.state_dagger runs/dagger/control-2k --out data/state/dagger/control-2k \
    > runs/logs/control-2k-convert.log 2>&1 || { say "conversion failed"; exit 1; }
  say "converted: $(du -sh data/state/dagger/control-2k | cut -f1)"
  $M volume put --force brawl-lab-state data/state/dagger/control-2k /dagger/control-2k >/dev/null && say "uploaded /dagger/control-2k" || say "upload failed"
fi
say "all done"
