#!/bin/sh
set -eu
# Run inside the extracted bundle's project directory. This never runs the game.
# Each output path is new; checkpoints are never silently overwritten.
uv sync --locked --no-dev
case "${1:-}" in
  ppo)
    uv run --no-sync brawl-lab train-ppo --config configs/train.json \
      --checkpoint checkpoints/policy.pt --data data/train --out checkpoints/updated-policy.pt --device cuda
    ;;
  world)
    uv run --no-sync brawl-lab train-world --config configs/train.json \
      --train-data data/train --valid-data data/valid --out checkpoints/world.pt --device cuda
    ;;
  *) echo 'Usage: sh cloud/train.sh ppo|world' >&2; exit 2 ;;
esac
