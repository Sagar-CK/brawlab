#!/bin/zsh
# Re-render every video page on the render-only copy R9 (logs the camera), then rebuild each page with the AI ring.
cd "$(dirname "$0")/.."
jobs=(
  runs/arena/eval-451h-s20k/matches/BrawlhallaAirA1-m000001-1792958834920.json:runs/viewer/arena/eval-451h-s20k/BrawlhallaAirA1-m000001-1792958834920.html
  runs/arena/eval-451h-s20k/matches/BrawlhallaAirA1-m000002-1792958984737.json:runs/viewer/arena/eval-451h-s20k/BrawlhallaAirA1-m000002-1792958984737.html
  runs/arena/eval-451h-s20k/matches/BrawlhallaAirA1-m000003-1792959149089.json:runs/viewer/arena/eval-451h-s20k/BrawlhallaAirA1-m000003-1792959149089.html
  runs/arena/eval-451h-s20k/matches/BrawlhallaAirA2-m000001-1792958836193.json:runs/viewer/arena/eval-451h-s20k/BrawlhallaAirA2-m000001-1792958836193.html
  runs/arena/smoke-weak-001/matches/BrawlhallaAirA1-m000001-1792952570575.json:runs/viewer/arena/smoke-weak-001-m1.html
  runs/arena/smoke-weak-001/matches/BrawlhallaAirA2-m000001-1792952573782.json:runs/viewer/arena/smoke-weak-001-m2.html
  runs/arena/eval-451h-s20k/matches/BrawlhallaAirA2-m000004-1792959266654.json:runs/viewer/arena/eval-451h-s20k/BrawlhallaAirA2-m000004-1792959266654.html
)
for j in $jobs; do
  header=${j%%:*}; page=${j#*:}; stem=${header:t:r}; out=runs/arena/render/cam/$stem
  if [ ! -f $out/camera.jsonl ]; then
    rm -rf $out
    uv run python -m brawl_lab.state_render $header --out $out --prefix R --instance 9 > runs/logs/render-cam-$stem.log 2>&1 || { echo "render failed: $stem"; continue; }
  fi
  uv run python -m brawl_lab.state_viewer --arena $header --render $out --out $page >> runs/logs/render-cam-$stem.log 2>&1
  if grep -q '"camera":{' $page; then echo "ring ready: $stem"; else echo "no ring (replay differs): $stem"; fi
done
echo done
