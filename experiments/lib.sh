# Helpers for the round scripts (source it from the repository root): Modal runs, budget, fetching, arena evals.
# BUDGET: metered USD per calendar month (the user, Oct 31: $70 billed on top of Modal's $30 credit), checked against
# metered so far plus the worst case of the runs about to start (their --timeout-minutes at RATE USD per hour).
setopt nullglob
say() { echo "$(date +%H:%M:%S) $*"; }
M=(uv run --quiet modal)
PY=.venv/bin/python
BUDGET=${BUDGET:-100} RATE=6
metered() { for _ in 1 2 3; do m=$($M billing summary 2>/dev/null | awk '/Metered Cost/ {print $3}'); [[ -n $m ]] && { echo $m; return; }; sleep 30; done; }
live() { $M app list --json | python3 experiments/modal_live.py; }
stop_live() { for id in $(live); do say "stopping Modal app $id"; $M app stop --yes $id; done; }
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
  upload $set
}
upload() {  # set: data/state/dagger/SET to /dagger/SET, retried
  for _ in 1 2 3; do
    $M volume put --force brawl-lab-state data/state/dagger/$1 /dagger/$1 >/dev/null 2>&1 && { say "uploaded /dagger/$1"; return 0; }
    sleep 60; wait_net
  done
  say "$1 upload failed"; return 1
}
collected() { python3 -c "import json; print(json.load(open('runs/dagger/$1/report.json'))['complete'])" 2>/dev/null || echo 0; }
wait_net() { until $M app list --json >/dev/null 2>&1; do sleep 60; done; }
app_state() {  # app id -> its state ("" if not listed)
  $M app list --json 2>/dev/null | python3 -c "import json, sys; print(next((a['state'] for a in json.load(sys.stdin) if a['app_id'] == '$1'), ''))"
}
finished() { $M volume ls brawl-lab-state /runs/$1 2>/dev/null | grep -q metrics.json; }  # written at a run's end
train() {  # name init extra-frac steps every cap-minutes "flags" manifests...
  # Detached, so a dropped connection doesn't stop the run: when the client exits, follow the app while it runs; if it
  # stopped before the end, launch it again (train_v5 --resume continues from last.pt). Done when metrics.json exists.
  local name=$1 init=$2 frac=$3 steps=$4 every=$5 cap=$6 flags=$7; shift 7
  local log=runs/logs/modal-$name.log try app state
  for try in 1 2 3 4; do
    $M run --detach cloud/modal_v5.py --name $name --timeout-minutes $cap --extra "--init $init --extra-manifest $* \
--extra-val-manifest /vol/dagger/control-1k/manifest.json --lr 1e-4 --warmup 50 --wandb-group control-all \
--extra-frac $frac --steps $steps --eval-every $every --ckpt-every $every $flags" >> $log 2>&1
    wait_net
    app=$(grep -o 'ap-[A-Za-z0-9]\{20,\}' $log | tail -1)
    while [[ -n $app ]]; do
      state=$(app_state $app)
      [[ -z $state || $state == *stop* ]] && break
      $M app logs -f $app >> $log 2>&1 || { sleep 60; wait_net; }
    done
    finished $name && break
    say "$name stopped before the end (try $try); launching it again from its last checkpoint"
    sleep 30
  done
  say "$name done: $(finished $name && echo finished || echo NOT finished); lowest held-out loss (step, loss): $(best_step $name)"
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
  for _ in 1 2 3; do
    $M volume get --force brawl-lab-state /runs/$1/$f runs/modal/$1/$f >/dev/null 2>&1 && break
    sleep 30; wait_net
  done
  $M volume get --force brawl-lab-state /runs/$1/metrics.json runs/modal/$1/metrics.json >/dev/null 2>&1
  [[ -f runs/modal/$1/$f ]] && echo runs/modal/$1/$f || say "$1: no $f" >&2
}
evaluate() {  # name step first [seed]: the arena evaluation of that run's checkpoint on copies first..first+2
  local name=$1 step=$2 first=$3 seed=${4:-0} out=runs/arena/native-$1-s$2 ckpt
  (( seed )) && out=$out-seed$seed
  ckpt=$(fetch $name $step)
  [[ -f $ckpt ]] || { say "$name: no checkpoint for step $step, no eval"; return; }
  say "$name step $step: eval (seed $seed) on E$first-E$((first + 2)) -> $out"
  $PY -m brawl_lab.state_arena $ckpt --prefix E --first $first --instances 3 --seed $seed --device mps --out $out \
    --levels 6 7 8 --matches 30 $([[ -d $out ]] && echo --resume) > runs/logs/eval-${out#runs/arena/}.log 2>&1 \
    || say "$name: eval failed (runs/logs/eval-${out#runs/arena/}.log)"
  rm -f $out/policy-*.pt
  (( seed )) || uv run --quiet python -m brawl_lab.state_wandb $name --report $out/report.json --key arena_native_s$step \
    > runs/logs/wandb-native-$name-s$step.log 2>&1 || say "$name: W&B logging failed"
  python3 -c "import json; r=json.load(open('$out/report.json')); o=r['overall']; print('$name step $step seed $seed', {k: f\"{v['wins']} of {v['matches']}\" for k, v in r['by_level'].items()}, '- stocks taken', o['stocks_taken'], '-', r['complete'], 'of', r['planned'], 'complete')" \
    || say "$name: no report"
}
gone() { local p; for p in $@; do while kill -0 $p 2>/dev/null; do sleep 15; done; done; }  # wait for processes that aren't our children
