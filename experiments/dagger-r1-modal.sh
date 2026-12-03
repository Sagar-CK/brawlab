#!/bin/zsh
# DAgger round 1, Modal and evaluation part (approved Oct 27, 2026; budget: about $1-2 of $55-80 left).
# Upload both data sets, fine-tune the DAgger and control arms from the 29M on two H100s (hard 45-minute stop each),
# make sure no Modal app is left running, download, evaluate on the laptop (arena A1-A3, the standard 60-match
# schedule, as the baseline), and log everything to W&B (project brawl-lab, group dagger).
cd "$(dirname "$0")/.."
say() { echo "$(date +%H:%M:%S) $*"; }
M=(uv run --quiet modal)
stop_live() {  # stop any Modal app still running
  for id in $($M app list --json | python3 experiments/modal_live.py); do say "stopping Modal app $id"; $M app stop $id; done
}
while pgrep -f dagger-r1-local.sh >/dev/null; do sleep 30; done
grep -q converted runs/logs/dagger-r1-local.out || { say "local part did not finish; stopping"; exit 1; }
for set in r1 r1-control; do
  $M volume put --force brawl-lab-state data/state/dagger/$set /dagger/$set >/dev/null || { say "upload $set failed"; exit 1; }
  $M volume ls brawl-lab-state /dagger/$set | grep -q manifest.json || { say "no /dagger/$set/manifest.json on the volume"; $M volume ls brawl-lab-state /dagger/$set | head; exit 1; }
  say "uploaded $set: $($M volume ls brawl-lab-state /dagger/$set | wc -l | tr -d ' ') files"
done
COMMON="--init /vol/runs/v5-512x8/policy-best.pt --extra-val-manifest /vol/dagger/r1/manifest.json --extra-frac 0.25 --steps 2000 --lr 1e-4 --warmup 100 --eval-every 250 --ckpt-every 1000 --wandb-group dagger"
say "fine-tunes starting"
$M run cloud/modal_v5.py --name v5-512x8-dagger-r1 --timeout-minutes 45 \
  --extra "$COMMON --extra-manifest /vol/dagger/r1/manifest.json" > runs/logs/modal-v5-512x8-dagger-r1.log 2>&1 &
p1=$!
sleep 20
$M run cloud/modal_v5.py --name v5-512x8-control-r1 --timeout-minutes 45 \
  --extra "$COMMON --extra-manifest /vol/dagger/r1-control/manifest.json" > runs/logs/modal-v5-512x8-control-r1.log 2>&1 &
p2=$!
wait $p1; s1=$?
wait $p2; s2=$?
say "fine-tunes exited: dagger $s1, control $s2"
sleep 15
stop_live
say "Modal apps still running: $($M app list --json | python3 experiments/modal_live.py | wc -l | tr -d ' ')"
for name in v5-512x8-dagger-r1 v5-512x8-control-r1; do
  mkdir -p runs/modal/$name
  for f in policy.pt policy-best.pt metrics.json; do
    $M volume get --force brawl-lab-state /runs/$name/$f runs/modal/$name/$f >/dev/null 2>&1 || say "$name: no $f"
  done
done
say "spend today: $($M billing report --for today --json | python3 -c 'import json,sys; print(round(sum(float(r["cost"]) for r in json.load(sys.stdin)), 2))') USD (full hours only)"
$M billing summary | grep -E 'Metered|Credits|Billed'
for name set in v5-512x8-dagger-r1 r1 v5-512x8-control-r1 r1-control; do
  [[ -f runs/modal/$name/policy.pt ]] || { say "$name: no checkpoint, no eval"; continue; }
  out=runs/arena/eval-$name
  say "$name: eval -> $out"
  uv run python -m brawl_lab.state_arena runs/modal/$name/policy.pt --out $out --instances 3 --device mps \
    $([[ -d $out ]] && echo --resume) > runs/logs/eval-$name.log 2>&1 || say "$name: eval failed (runs/logs/eval-$name.log)"
  rm -f $out/policy-policy.pt
  uv run --quiet python -m brawl_lab.state_wandb $name --report $out/report.json --data data/state/dagger/$set/manifest.json \
    > runs/logs/wandb-$name.log 2>&1 || say "$name: W&B logging failed"
  python3 -c "import json; r=json.load(open('$out/report.json')); print('$name', {k: v['win_rate'] for k, v in r['by_level'].items()}, 'overall', r['overall']['win_rate'])"
done
say "all done"
