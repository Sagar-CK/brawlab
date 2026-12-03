#!/bin/zsh
cd "$(dirname "$0")/.."
setopt nullglob
say() { echo "$(date +%H:%M:%S) $*"; }
M=(uv run --quiet modal)
PY=.venv/bin/python
BUDGET=120 RATE=6
CUTOFF=$(date -j -f "%Y-%m-%d %H:%M" "2026-10-31 09:45" +%s)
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
on_volume() { $M volume ls brawl-lab-state /dagger/$1 2>/dev/null | grep -q manifest.json; }
matches_in() { python3 -c "import json; print(json.load(open('data/state/dagger/$1/manifest.json'))['summary']['matches'])" 2>/dev/null || echo 0; }
convert() {  # set run-dirs...: convert into data/state/dagger/SET and upload as /dagger/SET
  local set=$1; shift
  $PY -m brawl_lab.state_dagger $@ --out data/state/dagger/$set > runs/logs/$set-convert.log 2>&1 \
    && say "converted $set: $(matches_in $set) matches, $(du -sh data/state/dagger/$set | cut -f1)" || say "$set conversion failed"
  $M volume put --force brawl-lab-state data/state/dagger/$set /dagger/$set >/dev/null && say "uploaded /dagger/$set" \
    || say "$set upload failed"
}
collected() { python3 -c "import json; print(json.load(open('runs/dagger/$1/report.json'))['complete'])" 2>/dev/null || echo 0; }
train() {  # name init extra-frac steps every cap-minutes manifests...
  local name=$1 init=$2 frac=$3 steps=$4 every=$5 cap=$6; shift 6
  $M run --detach cloud/modal_v5.py --name $name --timeout-minutes $cap --extra "--init $init --extra-manifest $* \
--extra-val-manifest /vol/dagger/control-1k/manifest.json --lr 1e-4 --warmup 50 --wandb-group control-all \
--extra-frac $frac --steps $steps --eval-every $every --ckpt-every $every" > runs/logs/modal-$name.log 2>&1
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
EVALS=(baseline=runs/arena/native-v5-512x8 c1k-2000=runs/arena/native-v5-512x8-c1k-2000)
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


# Round 6, the morning of Oct 31 (the user: keep going until about 11 AM, do any retraining needed with Modal under the
# cap). Round 5b's held-out loss fell again with 7,744 matches (best: frac 0.5 for 7,500 steps, 0.1618; frac 0.25 for
# 12,500, 0.1622), and in the arena more data keeps raising hits dealt (8.6, 17.2, 20.1 per minute; the teacher 33.4).
# 1. When night2.sh is done: collect seeds 305 (E1-E3) and 306 (E4-E6), shuffled, relaunching copies every 40
#    matches (they slow down with age), until CUTOFF; convert both into control-4k and upload it.
# 2. Round 6 on all of the bot's matches: round 5b's two best settings, lengths scaled by the matches in hand.
# 3. Evaluate both (E1-E3, E4-E6), compare with everything so far.
while pgrep -f "zsh experiments/night2.sh" >/dev/null; do sleep 30; done
say "night2.sh is done; collecting seeds 305 and 306 until the cutoff"
rm -f runs/dagger/STOP-collect2
$PY -m brawl_lab.state_arena --reference --prefix E --first 1 --instances 3 --as-level 8 \
  --schedule-file runs/dagger/schedule-305.json --seed 305 --out runs/dagger/control-4k --recycle 40 \
  --stop-file runs/dagger/STOP-collect2 > runs/dagger/control-4k.log 2>&1 &
sleep 10
$PY -m brawl_lab.state_arena --reference --prefix E --first 4 --instances 3 --as-level 8 \
  --schedule-file runs/dagger/schedule-306.json --seed 306 --out runs/dagger/control-4k-b --recycle 40 \
  --stop-file runs/dagger/STOP-collect2 > runs/dagger/control-4k-b.log 2>&1 &
while (( $(date +%s) < CUTOFF )); do sleep 60; done
say "cutoff: stopping the collections"
touch runs/dagger/STOP-collect2
wait
say "collected: control-4k $(collected control-4k), control-4k-b $(collected control-4k-b)"
convert control-4k runs/dagger/control-4k runs/dagger/control-4k-b

SETS=()
for set in r1-control control-1k control-2k-b control-3k control-4k; do on_volume $set && SETS+=(/vol/dagger/$set/manifest.json) || say "no /dagger/$set; left out"; done
N=0; for set in r1-control control-1k control-2k-b control-3k control-4k; do N=$(( N + $(matches_in $set) )); done
r500() { echo $(( ($1 + 250) / 500 * 500 )); }
cap() { echo $(( $1 / 400 + 8 )); }
S50=$(r500 $(( 7500 * N / 7744 ))); S25=$(r500 $(( 12500 * N / 7744 )))
R6=()
if (( ${#SETS} >= 4 && N > 7744 )) && budget_ok $(( $(cap $S50) + $(cap $S25) )); then
  say "round 6 starting on ${SETS[*]} ($N matches): frac 0.5 for $S50 steps, frac 0.25 for $S25"
  R6=(v5-512x8-r6-f50-$S50 v5-512x8-r6-f25-$S25)
  train v5-512x8-r6-f50-$S50 /vol/runs/v5-512x8/policy-best.pt 0.5 $S50 500 $(cap $S50) $SETS &
  sleep 20
  train v5-512x8-r6-f25-$S25 /vol/runs/v5-512x8/policy-best.pt 0.25 $S25 500 $(cap $S25) $SETS &
  wait
  sleep 15; stop_live
  say "Modal apps still running: $(live | wc -l | tr -d ' ')"
else
  say "no round 6"
fi
EVALS+=(r5a-f50-3000@3000=runs/arena/native-v5-512x8-r5a-f50-3000-s3000)
for d in runs/arena/native-v5-512x8-r5b-*; do n=${d#runs/arena/native-v5-512x8-}; EVALS+=(${n%-s*}@${n##*-s}=$d); done
first=1
for name in $R6; do
  r=$(best_step $name); step=${r%% *}
  [[ -n $step ]] || { say "$name: no evaluations logged"; continue; }
  evaluate $name $step $first &
  EVALS+=(${name#v5-512x8-}@$step=runs/arena/native-$name-s$step)
  first=4
done
wait
$M billing summary | grep -E 'Metered|Credits|Billed'
uv run --quiet python analysis/compare_r2.py $EVALS > runs/logs/morning-compare.txt 2>&1
cat runs/logs/morning-compare.txt
say "all done"
