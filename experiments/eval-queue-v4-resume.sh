#!/bin/zsh
# Finish the v4 evals on the Mac GPU with collection reduced to 5 copies: resume 93M, then 15M; then collection back to 8-10.
cd "$(dirname "$0")/.."
say() { echo "$(date +%H:%M:%S) $*"; }
sup() {  # restart the collection supervisor with a given target / max / growth threshold
  pkill -f "scripts/overnight[.]py"; sleep 2
  (cd data/game-mod && nohup caffeinate -is python3 scripts/overnight.py --target $1 --max-instances $2 --min-instances 2 --until 09:00 \
    --matches-per-run 2000 --mem-free-low 15 --mem-free-high $3 >> collector-logs/overnight-native.out 2>&1 &)
}
sup 5 10 101
say "collection at 5 copies"
until [ $(pgrep -f "collector-apps/BrawlhallaC" | wc -l) -le 5 ]; do sleep 10; done
say "eval v4-768x12 (resume, mps)"
uv run python -m brawl_lab.state_arena runs/modal/v4-768x12-best.pt --levels 3 4 5 6 7 8 --matches 10 --instances 4 --device mps --out runs/arena/eval-v4-768x12 --resume >> runs/arena/logs/eval-v4-768x12.log 2>&1
say "done v4-768x12"
say "eval v4-384x6 (mps)"
uv run python -m brawl_lab.state_arena runs/modal/v4-384x6-best.pt --levels 3 4 5 6 7 8 --matches 10 --instances 4 --device mps --out runs/arena/eval-v4-384x6 >> runs/arena/logs/eval-v4-384x6.log 2>&1
say "done v4-384x6"
sup 8 10 35
say "collection back to 8 copies (up to 10)"
