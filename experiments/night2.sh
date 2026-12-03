#!/bin/zsh
# Round 5, overnight Oct 30-31, 2026. The user is asleep and the laptop is free ("u can setup anything u need go for
# it"): 6 copies. Round 4 showed 1,160 of the Chosen bot's own matches are used up (held-out loss is lowest when the
# learning rate has decayed at about 2,000 steps at extra-frac 0.25; longer runs or a heavier mix overfit), so the
# lever is more matches. Started by hand at 23:54-23:56, before this script:
#   E4-E6: control-2k-b, seed 302, the 1,815 matches left of 2,001 (resumed)
#   E1-E3: control-3k, seed 303, shuffled schedule (runs/dagger/schedule-303.json), until runs/dagger/STOP-collect
# This script:
# 1. When control-2k-b is done: convert and upload it, then E4-E6 collect seed 304 (control-3k-b, shuffled) until
#    STOP-collect. Round 5a on Modal from the 29M policy-best on r1-control + control-1k + control-2k-b (3,160 matches).
# 2. At CUTOFF: STOP-collect; convert control-3k + control-3k-b into one set and upload it. Round 5b on all of the
#    bot's matches (about 10,000), four runs. Meanwhile evaluate round 5a on E1-E3 and E4-E6.
# 3. Evaluate the three best of round 5b, then compare everything with the baseline and c1k-2000.
# Every run checkpoints at each evaluation; the checkpoint evaluated in the arena is the one with the lowest held-out
# bot-match loss (control-1k's val split, the same 64 matches as round 4). Arena evaluations: Hard, Extreme, Chosen,
# 30 each, seed 0, the round 2 schedule (E4-E6 with --first 4 play the same schedule positions as E1-E3).
cd "$(dirname "$0")/.."
setopt nullglob
say() { echo "$(date +%H:%M:%S) $*"; }
M=(uv run --quiet modal)
PY=.venv/bin/python
BUDGET=120 RATE=6
CUTOFF=$(date -j -f "%Y-%m-%d %H:%M" "2026-10-31 06:15" +%s)  # 05:00 at first; the user then allowed work until 10:00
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

# 1. control-2k-b, then seed 304 on E4-E6; round 5a (SKIP1=1: already done, on a restart after 03:45)
if [[ -n $SKIP1 ]]; then
  R5A=(v5-512x8-r5a-f25-5000 v5-512x8-r5a-f50-3000)
  say "restart: step 1 already done; round 5a: $R5A"
else
while pgrep -f -- "--out runs/dagger/control-2k-b" >/dev/null; do sleep 30; done
say "control-2k-b done: $(collected control-2k-b) of 2001"
convert control-2k-b runs/dagger/control-2k-b
if (( $(date +%s) < CUTOFF - 1800 )); then
  say "E4-E6: collecting seed 304 (control-3k-b) until the cutoff"
  $PY -m brawl_lab.state_arena --reference --prefix E --first 4 --instances 3 --as-level 8 \
    --schedule-file runs/dagger/schedule-304.json --seed 304 --out runs/dagger/control-3k-b \
    --stop-file runs/dagger/STOP-collect > runs/dagger/control-3k-b.log 2>&1 &
fi
SETS_A=()
for set in r1-control control-1k control-2k-b; do on_volume $set && SETS_A+=(/vol/dagger/$set/manifest.json) || say "no /dagger/$set; left out"; done
R5A=()
if (( ${#SETS_A} == 3 )) && budget_ok $(( 30 + 25 )); then
  say "round 5a starting on ${SETS_A[*]}"
  R5A=(v5-512x8-r5a-f25-5000 v5-512x8-r5a-f50-3000)
  train v5-512x8-r5a-f25-5000 /vol/runs/v5-512x8/policy-best.pt 0.25 5000 500 30 $SETS_A &
  sleep 20
  train v5-512x8-r5a-f50-3000 /vol/runs/v5-512x8/policy-best.pt 0.5 3000 500 25 $SETS_A &
else
  say "no round 5a"
fi
fi

# 2. the cutoff: stop collecting, convert, round 5b, evaluate round 5a meanwhile
while (( $(date +%s) < CUTOFF )); do sleep 60; done
say "cutoff: stopping the collections"
touch runs/dagger/STOP-collect
while pgrep -f -- "--stop-file runs/dagger/STOP-collect" >/dev/null; do sleep 10; done
say "collected: control-3k $(collected control-3k), control-3k-b $(collected control-3k-b)"
RUNS=()
for d in runs/dagger/control-3k runs/dagger/control-3k-b; do [[ -d $d/matches ]] && RUNS+=($d); done
(( ${#RUNS} )) && convert control-3k $RUNS
wait  # round 5a
sleep 15; stop_live
SETS_B=()
for set in r1-control control-1k control-2k-b control-3k; do on_volume $set && SETS_B+=(/vol/dagger/$set/manifest.json) || say "no /dagger/$set; left out"; done
R5B=()
# Calibration at 3,160 matches (03:30-03:56): frac 0.5 best at 3,000 steps (0.1672; 6,000 steps overfit, 0.1714), frac
# 0.25 at 5,000 (0.1675, still falling), the 90M worse (0.1809 at 3,000). So: the 29M only, lengths scaled by the matches
# now in hand, frac 0.5 at 2/3, 1 and 4/3 of the scaled length, and frac 0.25 at its scaled length.
N=$(( $(matches_in r1-control) + $(matches_in control-1k) + $(matches_in control-2k-b) + $(matches_in control-3k) ))
r500() { echo $(( ($1 + 250) / 500 * 500 )); }
S50=$(r500 $(( 3000 * N / 3160 ))); S25=$(r500 $(( 5000 * N / 3160 )))
LO=$(r500 $(( S50 * 2 / 3 ))); HI=$(r500 $(( S50 * 4 / 3 )))
cap() { echo $(( $1 / 400 + 8 )); }  # about 9.7 steps per second, evaluations and start-up on top
if (( ${#SETS_B} >= 3 && N > 3160 )) && budget_ok $(( $(cap $LO) + $(cap $S50) + $(cap $HI) + $(cap $S25) )); then
  say "round 5b starting on ${SETS_B[*]} ($N matches): frac 0.5 for $LO, $S50, $HI steps; frac 0.25 for $S25"
  R5B=()
  for spec in "0.5 $LO" "0.5 $S50" "0.5 $HI" "0.25 $S25"; do
    frac=${spec% *}; steps=${spec#* }; name=v5-512x8-r5b-f$(( ${frac#0.} < 10 ? ${frac#0.} * 10 : ${frac#0.} ))-$steps
    R5B+=($name)
    train $name /vol/runs/v5-512x8/policy-best.pt $frac $steps 500 $(cap $steps) $SETS_B &
    sleep 20
  done
else
  say "no round 5b"
fi
first=1
for name in $R5A; do
  r=$(best_step $name); step=${r%% *}
  [[ -n $step ]] || { say "$name: no evaluations logged"; continue; }
  evaluate $name $step $first &
  EVALS+=(${name#v5-512x8-}@$step=runs/arena/native-$name-s$step)
  first=4
done
wait  # round 5a evaluations and round 5b
sleep 15; stop_live
say "Modal apps still running: $(live | wc -l | tr -d ' ')"

# 3. evaluate the three best of round 5b (lowest held-out loss), two at a time
ranked=()
for name in $R5B; do r=$(best_step $name); [[ -n $r ]] && ranked+=("${r#* } $name ${r%% *}"); done
ranked=("${(@f)$(printf '%s\n' $ranked | sort -n | head -3)}")
say "round 5b by held-out loss: ${(j:; :)ranked}"
first=1
for entry in $ranked; do
  [[ -n $entry ]] || continue
  name=${${entry#* }%% *}; step=${entry##* }
  evaluate $name $step $first &
  EVALS+=(${${name#v5-512x8-}#v5-}@$step=runs/arena/native-$name-s$step)
  if (( first == 4 )); then wait; first=1; else first=4; fi
done
wait
$M billing summary | grep -E 'Metered|Credits|Billed'

uv run --quiet python analysis/compare_r2.py $EVALS > runs/logs/night2-compare.txt 2>&1
cat runs/logs/night2-compare.txt
say "all done"
