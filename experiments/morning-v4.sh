#!/bin/zsh
# After the overnight collection ends (09:00): v4 subset with slim copies → upload → pack v4 on Modal → four H100 runs.
cd "$(dirname "$0")/.."
say() { echo "$(date +%H:%M:%S) $*"; }
fail() { say "ERROR: $*"; exit 1; }
say "waiting for the overnight collection to end"
while pgrep -f "scripts/overnight[.]py" >/dev/null; do sleep 30; done
say "collection ended: $(tail -1 data/game-mod/collector-logs/overnight.log | cut -c1-120)"
uv run python -m brawl_lab.state_subset data/state/collector-manifest.json data/state/v4-manifest.json --slim-dir data/state/collector-v4 > runs/logs/v4-subset.log 2>&1 || fail "subset (runs/logs/v4-subset.log)"
say "v4 subset: $(grep -o '{"matches".*}' runs/logs/v4-subset.log)"
expected=$(python3 -c "import json; print(json.load(open('data/state/v4-manifest.json'))['summary']['matches'])")
modal volume put brawl-lab-state data/state/v4-manifest.json /v4-manifest.json > runs/logs/modal-upload-v4.log 2>&1 || fail "manifest upload"
say "uploading $(du -sh data/state/collector-v4 | cut -f1) of slim match files"
modal volume put brawl-lab-state data/state/collector-v4 /collector-v4 >> runs/logs/modal-upload-v4.log 2>&1 || fail "upload (runs/logs/modal-upload-v4.log)"
n=$(modal volume ls brawl-lab-state /collector-v4 2>/dev/null | grep -c "\.npz")
say "upload finished: $n of $expected files"
[ "$n" -lt "$expected" ] && fail "missing files on the volume"
modal run cloud/modal_train.py --action pack --packed v4 --manifest /v4-manifest.json --root /collector-v4 --inputs v4 > runs/logs/modal-pack-v4.log 2>&1 || fail "pack (runs/logs/modal-pack-v4.log)"
say "pack done: $(grep -o '{"rows".*}' runs/logs/modal-pack-v4.log)"
for cfg in "256 4 3e-4 500" "384 6 3e-4 500" "512 8 2e-4 1000" "768 12 1.5e-4 1000"; do
  set -- ${=cfg}
  name=sweep-v4-${1}x${2}
  nohup modal run --detach cloud/modal_train.py --name $name --packed v4 --extra "--steps 50000 --eval-every 1000 --ckpt-every 5000 --val-windows 32768 --width $1 --layers $2 --lr $3 --warmup $4 --wandb-group sweep-v4" > runs/logs/modal-$name.log 2>&1 &
  sleep 5
done
say "sweep launched"
