#!/bin/zsh
# Render the eval-451h-s20k matches that have viewer pages, then rebuild each page with its video.
cd "$(dirname "$0")/.."
for page in runs/viewer/arena/eval-451h-s20k/*.html; do
  stem=${page:t:r}
  header=runs/arena/eval-451h-s20k/matches/$stem.json
  out=runs/arena/render/eval-451h-s20k/$stem
  if [ ! -f $out/match.mp4 ]; then
    rm -rf $out; mkdir -p ${out:h}
    uv run python -m brawl_lab.state_render $header --out $out > runs/logs/render-$stem.log 2>&1 || { echo "render failed: $stem"; continue; }
  fi
  uv run python -m brawl_lab.state_viewer --arena $header --render $out --out $page >> runs/logs/render-$stem.log 2>&1 && echo "page rebuilt: $stem"
done
echo done
