"""Qualify the Boat single-tick packer on archived observations from both fighter slots."""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

from brawl_lab import state_v6
from brawl_lab.state_fields import COLUMNS, EXTRA_COLUMNS, V3_COLUMNS
from tick_inputs import STATUS, make_builder


def replay(folder, library):
    build = make_builder(state_v6.build, library)
    hashed_fields = (*state_v6.PER_TICK, "static")
    tick_count = sampled = 0
    timings = []
    slots = set()
    for path in sorted(folder.glob("diagnostics/*/*/parity-recordings/*.npz")):
        header = path.parent.parent / "matches" / path.with_suffix(".json").name
        h = json.loads(header.read_bytes())
        ids, slot = h["entity_ids"], h["policy"]["entity_index"]
        slots.add(slot)
        with np.load(path, allow_pickle=False) as z, np.load(header.with_suffix(".policy.npz")) as side:
            t, state = z["t_ms"], z["state"]
            world = [z[k] for k in ("items", "powers", "platforms", "spawner")]
            raw, names = z["raw"], list(z["raw_fields"])
            names_by_key = {**COLUMNS, **EXTRA_COLUMNS, **V3_COLUMNS}
            status = {k: raw[..., names.index(names_by_key[k])] for k in STATUS}
            reference = state_v6.build(t, state, status, *world, ids)
            captured = {k: side["input_" + k] for k in hashed_fields}
            capture_rows = np.searchsorted(t, side["input_t"])
            assert np.array_equal(t[capture_rows], side["input_t"])
            captures = dict(zip(capture_rows, range(len(capture_rows))))
            static = captured["static"][0]
            meta = dict(
                legends=np.array(static[:2][:: -1 if slot else 1]),
                stage=static[2],
                levels=np.array([static[3], 0][:: -1 if slot else 1]),
            )
            selected = np.union1d(capture_rows, np.linspace(0, len(t) - 1, 1024, dtype=int))
            for i in selected:
                s = slice(i, i + 1)
                args = (t[s], state[s], {k: v[s] for k, v in status.items()}, *(v[s] for v in world), ids)
                rec = build(*args, input_precision=state_v6.INPUT_PRECISION)
                for k in state_v6.PER_TICK:
                    want, got = reference[k][s], rec[k]
                    if got.shape != want.shape or got.dtype != want.dtype or got.tobytes() != want.tobytes():
                        raise ValueError((path.name, int(i), k, got, want))
                if i in captures:
                    chunk = state_v6.chunk_of({**rec, **meta}, 0, 1, slot)
                    for k in hashed_fields:
                        if chunk[k].tobytes() != captured[k][captures[i]].tobytes():
                            raise ValueError((path.name, int(i), k, "different from live observation"))
                    sampled += 1
                if len(timings) < 256 and tick_count % 4 == 0:
                    timings.append(
                        tuple(
                            np.array(a, copy=True)
                            if isinstance(a, np.ndarray)
                            else {k: v.copy() for k, v in a.items()}
                            if isinstance(a, dict)
                            else a
                            for a in args
                        )
                    )
                tick_count += 1
    if slots != {0, 1} or not sampled:
        raise ValueError("expected both fighter slots and archived live inputs")

    times = {"reference": [], "candidate": []}
    for repeat in range(4):
        order = (("reference", state_v6.build), ("candidate", build))
        for name, builder in order[:: (-1 if repeat % 2 else 1)]:
            start = time.perf_counter()
            for args in timings:
                builder(*args, input_precision=state_v6.INPUT_PRECISION)
            times[name].append((time.perf_counter() - start) * 1000 / len(timings))
    return dict(
        games=len(list(folder.glob("diagnostics/*/*/parity-recordings/*.npz"))),
        ticks=tick_count,
        live_ticks=sampled,
        slots=sorted(slots),
        per_tick_ms={k: statistics.median(v) for k, v in times.items()},
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("library", type=Path)
    ap.add_argument("folders", nargs="+", type=Path)
    args = ap.parse_args()
    for folder in args.folders:
        print(json.dumps({folder.name: replay(folder, args.library)}), flush=True)
