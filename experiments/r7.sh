#!/bin/zsh
cd "$(dirname "$0")/.."
setopt nullglob
say() { echo "$(date +%H:%M:%S) $*"; }
M=(uv run --quiet modal)
PY=.venv/bin/python
BUDGET=120 RATE=6
caffeinate -is -w $$ &!  # disowned: the waits below must not wait for it
metered() { for _ in 1 2 3; do m=$($M billing summary 2>/dev/null | awk '/Metered Cost/ {print $3}'); [[ -n $m ]] && { echo $m; return; }; sleep 30; done; }
live() { $M app list --json | python3 experiments/modal_live.py; }
stop_live() { for id in $(live); do say "stopping Modal app $id"; $M app stop $id; done; }
budget_ok() {  # worst-case GPU minutes
  python3 -c "
import sys
m, worst = float('$(metered)' or 'nan'), $1 / 60 * $RATE
print(f'Modal metered so far {m:.2f} USD; worst case {worst:.2f}; total {m + worst:.2f} of $BUDGET')
sys.exit(0 if m + worst <= $BUDGET else 1)"
}
train() {  # name init extra-frac steps every cap-minutes "flags" manifests...
  local name=$1 init=$2 frac=$3 steps=$4 every=$5 cap=$6 flags=$7; shift 7
  $M run --detach cloud/modal_v5.py --name $name --timeout-minutes $cap --extra "--init $init --extra-manifest $* \
--extra-val-manifest /vol/dagger/control-1k/manifest.json --lr 1e-4 --warmup 50 --wandb-group control-all \
--extra-frac $frac --steps $steps --eval-every $every --ckpt-every $every $flags" > runs/logs/modal-$name.log 2>&1
  local s=$?
  say "$name exited $s; lowest held-out loss (step, loss): $(best_step $name)"
}
best_step() {  # name -> "step loss" of the evaluation with the lowest held-out bot-match loss
  python3 - runs/logs/modal-$1.log <<'EOF'
import json, sys
best = None
for line in open(sys.argv[1], errors="replace"):
    if line.startswith("{") and '"extra"' in line:
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if m.get("step") and (best is None or m["extra"]["loss"] < best["extra"]["loss"]):
            best = m
print(f"{best['step']} {best['extra']['loss']:.4f}" if best else "")
EOF
}
fetch() {  # name step -> local path of that checkpoint (empty if the download failed)
  local f=ckpt-$(printf %06d $2).pt
  mkdir -p runs/modal/$1
  $M volume get --force brawl-lab-state /runs/$1/metrics.json runs/modal/$1/metrics.json >/dev/null 2>&1
  $M volume get --force brawl-lab-state /runs/$1/$f runs/modal/$1/$f >/dev/null 2>&1 && echo runs/modal/$1/$f \
    || say "$1: no $f" >&2
}
evaluate() {  # name step first: the arena evaluation of that run's checkpoint on copies first..first+2
  local name=$1 step=$2 first=$3 out=runs/arena/native-$1-s$2 ckpt
  ckpt=$(fetch $name $step)
  [[ -f $ckpt ]] || { say "$name: no checkpoint for step $step, no eval"; return; }
  say "$name step $step: eval on E$first-E$((first + 2)) -> $out"
  $PY -m brawl_lab.state_arena $ckpt --prefix E --first $first --instances 3 --seed 0 --device mps --out $out \
    --levels 6 7 8 --matches 30 $([[ -d $out ]] && echo --resume) > runs/logs/eval-native-$name-s$step.log 2>&1 \
    || say "$name: eval failed (runs/logs/eval-native-$name-s$step.log)"
  rm -f $out/policy-*.pt
  uv run --quiet python -m brawl_lab.state_wandb $name --report $out/report.json --key arena_native_s$step \
    > runs/logs/wandb-native-$name-s$step.log 2>&1 || say "$name: W&B logging failed"
  python3 -c "import json; r=json.load(open('$out/report.json')); o=r['overall']; print('$name step $step', {k: f\"{v['wins']} of {v['matches']}\" for k, v in r['by_level'].items()}, '- stocks taken', o['stocks_taken'], '-', r['complete'], 'of', r['planned'], 'complete')" \
    || say "$name: no report"
}


# Round 7, Oct 31 afternoon (the user: "lets do it" to the loss-weighting and 90M runs, about $10 on Modal). Round 6
# raised hits dealt with data but not defence: hits taken per minute stayed about 36 from 1,160 to 9,827 matches (the
# teacher 27). All three runs use round 6's data (9,827 matches) and its best recipe, frac 0.25 for 16,000 steps:
#   tw3: --threat-weight 3, ticks where the opponent attacks within 400 units count 4x (about 20% of ticks)
#   cw2: --change-weight 2, ticks where the teacher's buttons change count 3x (about 13% of ticks)
#   90M: v5-768x12 at frac 0.5 for 9,500 steps (round 6's other setting); arena only if it beats round 6's loss
# The arena evaluations run one at a time on 3 copies (the user is on the laptop), against r6-f25-16000@15500.
SETS=(/vol/dagger/{r1-control,control-1k,control-2k-b,control-3k,control-4k}/manifest.json)
R6_LOSS=0.1615
TW=v5-512x8-r7-f25-16000-tw3 CW=v5-512x8-r7-f25-16000-cw2 BIG=v5-768x12-r7-f50-9500
if budget_ok $(( 48 + 48 + 50 )); then
  say "round 7 starting: $TW, $CW, $BIG"
  train $TW /vol/runs/v5-512x8/policy-best.pt 0.25 16000 500 48 "--threat-weight 3" $SETS &
  sleep 20
  train $CW /vol/runs/v5-512x8/policy-best.pt 0.25 16000 500 48 "--change-weight 2" $SETS &
  sleep 20
  train $BIG /vol/runs/v5-768x12/policy-best.pt 0.5 9500 500 50 "" $SETS &
  wait
  sleep 15; stop_live
  say "Modal apps still running: $(live | wc -l | tr -d ' ')"
else
  say "over budget: no round 7"; exit 1
fi
EVALS=(baseline=runs/arena/native-v5-512x8 c1k-2000=runs/arena/native-v5-512x8-c1k-2000
       r6-f25-16000@15500=runs/arena/native-v5-512x8-r6-f25-16000-s15500 r6-f50-9500@9500=runs/arena/native-v5-512x8-r6-f50-9500-s9500)
DEFENCE=(r6f25=runs/arena/native-v5-512x8-r6-f25-16000-s15500)
for name in $TW $CW $BIG; do
  r=$(best_step $name); step=${r%% *}; loss=${r##* }
  [[ -n $step ]] || { say "$name: no evaluations logged"; continue; }
  if [[ $name == $BIG ]] && ! python3 -c "import sys; sys.exit(0 if $loss < $R6_LOSS else 1)"; then
    say "$name: held-out loss $loss is not below round 6's $R6_LOSS; no arena evaluation"; continue
  fi
  evaluate $name $step 1
  EVALS+=(${name#v5-}@$step=runs/arena/native-$name-s$step)
  case $name in *tw3) l=tw3;; *cw2) l=cw2;; *) l=90m;; esac
  DEFENCE+=($l=runs/arena/native-$name-s$step)
done
$M billing summary | grep -E 'Metered|Credits|Billed'
uv run --quiet python analysis/compare_r2.py $EVALS > runs/logs/r7-compare.txt 2>&1
$PY analysis/defense_analysis.py $DEFENCE teacher=runs/dagger/control-4k --max 300 >> runs/logs/r7-compare.txt 2>&1
cat runs/logs/r7-compare.txt
say "all done"
