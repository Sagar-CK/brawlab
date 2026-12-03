#!/bin/zsh
# Pick the faster copy count (13 vs 10) for the v3 overnight run: 10 minutes each, including a convert pass.
cd "$(dirname "$0")/../data/game-mod"
say() { echo "$(date +%H:%M:%S) $*"; }
sup() {
  pkill -f "scripts/overnight[.]py"; while pgrep -qf "brawl_lab.collector_dataset|brawl_lab.state_manifest"; do sleep 5; done
  nohup caffeinate -is python3 scripts/overnight.py --target $1 --max-instances $1 --min-instances 2 --until 09:00 --matches-per-run 2000 \
    --mem-free-low 15 --mem-free-high 101 --out data/state/collector-v3 --manifest data/state/collector-v3-manifest.json \
    --build-prefix brawl-lab-collector-3 >> collector-logs/overnight-v3.out 2>&1 &
}
r13=$(python3 /tmp/coll_rate10.py); say "13 copies: $r13 game-hours per hour"
sup 10; sleep 120
r10=$(python3 /tmp/coll_rate10.py); say "10 copies: $r10 game-hours per hour"
if [ $r13 -gt $(( r10 * 103 / 100 )) ]; then
  # back to 13: copies 11-13 need to be relaunched
  pkill -f "scripts/overnight[.]py"; while pgrep -qf "brawl_lab.collector_dataset|brawl_lab.state_manifest"; do sleep 5; done
  nohup caffeinate -is python3 scripts/overnight.py --target 13 --max-instances 14 --min-instances 2 --until 09:00 --matches-per-run 2000 \
    --mem-free-low 15 --mem-free-high 101 --out data/state/collector-v3 --manifest data/state/collector-v3-manifest.json \
    --build-prefix brawl-lab-collector-3 >> collector-logs/overnight-v3.out 2>&1 &
  say "keeping 13 copies"
else
  say "keeping 10 copies"
fi
