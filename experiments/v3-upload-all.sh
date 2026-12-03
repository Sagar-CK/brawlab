#!/bin/zsh
# Upload all v3 shards to the Modal volume (brawl-lab-state:/v3) after the first two finish.
cd "$(dirname "$0")/.."
while pgrep -f "brawl_lab[.]state_shards.*--only" >/dev/null; do sleep 10; done
uv run python -m brawl_lab.state_shards data/state/collector-v3-manifest.json /tmp/v3-shards --root data/state/collector-v3 --upload brawl-lab-state:/v3
