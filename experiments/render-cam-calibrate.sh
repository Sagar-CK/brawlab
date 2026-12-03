#!/bin/zsh
# Wait for the other thread's arena eval to finish, then render one match on the render-only copy A9 with camera logging.
cd "$(dirname "$0")/.."
while pgrep -qf "brawl_lab.state_arena"; do sleep 30; done
M=BrawlhallaAirA2-m000002-1792959019915
rm -rf runs/arena/render/cam/$M; mkdir -p runs/arena/render/cam
uv run python -m brawl_lab.state_render runs/arena/eval-451h-s20k/matches/$M.json --out runs/arena/render/cam/$M --instance 9 > runs/logs/render-cam-$M.log 2>&1
echo "render exit $?"; tail -c 400 runs/logs/render-cam-$M.log; wc -l runs/arena/render/cam/$M/camera.jsonl
