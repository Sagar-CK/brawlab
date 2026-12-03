"""Keep one entry per match seed in a converted teacher set (state_dagger's manifest.json), and delete the converted
files of the dropped entries. Before the Nov 1 resume fix, a resumed collection replayed matches it had already played
(identical copies, same seed). The full manifest is kept as manifest-with-duplicates.json.

Usage: python analysis/dedup_manifest.py data/state/dagger/SET [...]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path


def dedup(folder):
    path = folder / "manifest.json"
    manifest = json.loads(path.read_text())
    seen, kept, dropped = set(), [], []
    for m in manifest["matches"]:
        (dropped if m["seed"] in seen else kept).append(m)
        seen.add(m["seed"])
    (folder / "manifest-with-duplicates.json").write_text(path.read_text())
    keep_files = {m["file"] for m in kept}
    for m in dropped:
        if m["file"] not in keep_files:
            (folder / m["file"]).unlink(missing_ok=True)
    hours = defaultdict(float)
    for m in kept:
        hours[m["split"]] += m["minutes"] / 60
    summary = dict(manifest["summary"], matches=len(kept), hours={k: round(v, 2) for k, v in sorted(hours.items())},
                   duplicates_removed=len(dropped))
    path.write_text(json.dumps({"summary": summary, "matches": kept}, indent=1))
    print(f"{folder}: {len(kept)} matches kept, {len(dropped)} duplicates removed")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        dedup(Path(arg))
