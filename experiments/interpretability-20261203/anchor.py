"""Pick one filmed moment to illustrate the input edit, and locate it in its video frame.

The filmed game is the one behind Figure 1. Among its moments that pass the edit's own rule
and fall on a filmed tick, take the one where moving the opponent from 800 to 100 units
raises the last checkpoint's attack probability the most. It is an example of the edit
working, so the figure's curves, which average every moment, carry the prevalence. Then fit
the frame's camera to the stage floor, so that recorded positions and the edited opponent
placements can be drawn on the real frame.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

import edits
from common import FIGURES, GAMES, REPO, RUNS, Game, digest, load_index, load_policy, observation

FILM = "ppo-bots-20261128/chosen-film/Petra-vs-Chosen-Lin-Fei.mp4"  # one frame every second tick


def frame(path, number):
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "frame.png"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-vf", f"select=eq(n\\,{number})",
                        "-fps_mode", "passthrough", "-frames:v", "1", "-update", "1", str(out)], check=True)
        return Image.open(out).convert("RGB")


def floor(image, surfaces, height):
    """Pixel row and ends of the white floor at world `height`, and the pixels per unit they imply."""
    white = np.asarray(image).min(-1) > 200
    runs = []
    for row in white:
        edges = np.flatnonzero(np.diff(np.concatenate([[0], row.astype(np.int8), [0]])))
        runs.append([(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= 25])
    cover = np.array([sum(b - a for a, b in line) for line in runs])
    band = np.flatnonzero(cover >= cover.max() / 2)
    band = band[band >= band[cover[band].argmax()] - 12]  # ignore bright rows far above the floor
    left, right = min(a for r in band for a, _ in runs[r]), max(b for r in band for _, b in runs[r])
    spans = [(a, b) for h, a, b in surfaces if abs(h - height) <= 5]
    world_left, world_right = min(a for a, _ in spans), max(b for _, b in spans)
    return dict(row=int(band[0]), left=int(left), right=int(right), world_left=world_left, world_right=world_right,
                world_height=height, pixels_per_unit=(right - left) / (world_right - world_left))


def main():
    snapshot = json.loads((REPO / "docs/figures/game-state/snapshot.json").read_bytes())
    assert digest(RUNS / FILM) == snapshot["video_sha256"]
    entry = next(e for e in load_index("development") if e["games"] == snapshot["checkpoint_games"]
                 and e["setup_id"] == snapshot["fixture"] and e["policy_slot"] == snapshot["policy_slot"])
    game = Game(entry)
    responses, ticks, shifts = [], None, None
    for games in GAMES:
        policy, checkpoint = load_policy(games)
        if ticks is None:
            surfaces = edits.floors(checkpoint["assets"]["stages"][game.stage])
            filmed = [(t, shift) for t, shift in edits.qualifying(game, surfaces) if t % 2 == 0]
            ticks, shifts = np.array([t for t, _ in filmed]), np.array([shift for _, shift in filmed], np.float32)
        obs = observation(entry, checkpoint)
        windows = [edits.edited(obs, t, s) for t, row in zip(ticks, shifts) for s in (0.0, *row)]
        responses.append(edits.press_probabilities(policy, windows).reshape(len(ticks), len(edits.TARGETS) + 1, 3))
    responses = np.stack(responses, 2)  # [moment, unedited + targets, checkpoint, button]
    near, far = 1 + edits.TARGETS.index(100), 1 + edits.TARGETS.index(800)
    rise = responses[:, near, -1, 0] - responses[:, far, -1, 0]
    for choice in np.argsort(-rise):
        tick = int(ticks[choice])
        image = frame(RUNS / FILM, tick // 2)
        fit = floor(image, surfaces, float(game.y[tick, 0]) + 1)
        if 2 < fit["left"] and fit["right"] < image.width - 2 and .2 < fit["pixels_per_unit"] < .6:
            break

    def pixel(x, y):
        scale = fit["pixels_per_unit"]
        return [round(fit["left"] + scale * (x - fit["world_left"]), 1), round(fit["row"] + scale * (y + 1 - fit["world_height"]), 1)]

    side = 1 if game.x[tick, 1] >= game.x[tick, 0] else -1
    FIGURES.mkdir(parents=True, exist_ok=True)
    image.save(FIGURES / "moment.jpg", quality=92)
    moment = dict(
        fixture=entry["setup_id"], policy_slot=entry["policy_slot"], checkpoint_games=entry["games"], tick=tick,
        time_ms=tick * 16, video_frame=tick // 2, video_sha256=snapshot["video_sha256"], stage=snapshot["stage"],
        candidates=len(ticks), rank_by_rise=int(np.flatnonzero(np.argsort(-rise) == choice)[0]) + 1,
        recorded_distance=round(float(abs(game.x[tick, 0] - game.x[tick, 1])), 1), camera=fit,
        fighters=[dict(name=f["name"], role=f["role"], x=round(float(game.x[tick, i]), 1), y=round(float(game.y[tick, i]), 1),
                       pixel=pixel(game.x[tick, i], game.y[tick, i])) for i, f in enumerate(snapshot["fighters"])],
        placements=[dict(distance=d, x=round(float(game.x[tick, 0] + side * d), 1),
                         pixel=pixel(game.x[tick, 0] + side * d, game.y[tick, 1])) for d in edits.TARGETS],
        percent_per_tick={str(games): {name: [round(100 * float(v), 3) for v in responses[choice, :, c, b]]
                                       for b, name in enumerate(("attack", "jump", "dodge"))}
                          for c, games in enumerate(GAMES)},
        columns=["recorded", *edits.TARGETS])
    (FIGURES / "moment.json").write_text(json.dumps(moment, indent=1) + "\n")
    print(json.dumps({k: moment[k] for k in ("tick", "time_ms", "video_frame", "candidates", "rank_by_rise",
                                             "recorded_distance", "camera", "fighters")}, indent=1))
    print("rise of the last checkpoint's attack probability, 800 to 100 units, percent:",
          np.percentile(100 * rise, [0, 25, 50, 75, 90, 100]).round(2))


if __name__ == "__main__":
    main()
