"""Cut two film strips from the filmed game: a string of attacks, and a dodge that is answered.

The filmed game is the one behind Figure 1. Both examples are picked by rule from the measures
in skills.py. They show what is being counted, and the tables carry how often it happens.

string   the first string with the most attacks, with a frame at each attack's first hit
dodge    the first threat that is dodged, misses and is answered, with frames at the threat's
         first tick, at the invulnerable tick with the fighters closest, and at the answer's
         first hit

The film keeps every second tick, so each frame is the first filmed tick at or after the chosen
one. Each frame is cropped around the two fighters, whose pixel positions come from fitting the
camera to the stage floor as anchor.py does.
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np
import torch
from PIL import Image

import anchor
import edits
import skills
from common import CHECKPOINTS, FIGURES, REPO, RUNS, TICK_SECONDS, Game, digest, load_index

WIDTH, HEIGHT, LIFT = 320, 180, 30  # crop in film pixels, centred this far above the fighters' feet


def cameras(images, surfaces):
    """For each frame, a function from a recorded position to its pixel."""
    height, _, _ = max(surfaces, key=lambda surface: surface[2] - surface[1])  # the main floor
    fits = [anchor.floor(image, surfaces, height) for image in images]
    whole = [i for i, (fit, image) in enumerate(zip(fits, images)) if 2 < fit["left"] and fit["right"] < image.width - 2]
    out = []
    for i, (fit, image) in enumerate(zip(fits, images)):
        # A floor end cut off by the frame gives no scale: borrow the nearest frame that shows both ends.
        scale = fits[min(whole, key=lambda other: abs(other - i))]["pixels_per_unit"]
        end = "left" if fit["left"] > 2 else "right"
        assert end == "left" or fit["right"] < image.width - 2
        out.append(lambda x, y, fit=fit, end=end, scale=scale: (
            fit[end] + scale * (x - fit[f"world_{end}"]), fit["row"] + scale * (y + 1 - height)))
    return out


def strip(name, game, surfaces, ticks, labels, names):
    filmed = [int(tick + tick % 2) for tick in ticks]
    images = [anchor.frame(RUNS / anchor.FILM, tick // 2) for tick in filmed]
    sheet, frames = Image.new("RGB", (WIDTH * len(filmed), HEIGHT)), []
    for i, (tick, image, pixel, label) in enumerate(zip(filmed, images, cameras(images, surfaces), labels)):
        feet = [pixel(float(game.x[tick, who]), float(game.y[tick, who])) for who in (0, 1)]
        left = int(round(min(max(np.mean([x for x, _ in feet]) - WIDTH / 2, 0), image.width - WIDTH)))
        top = int(round(min(max(np.mean([y for _, y in feet]) - LIFT - HEIGHT / 2, 0), image.height - HEIGHT)))
        sheet.paste(image.crop((left, top, left + WIDTH, top + HEIGHT)), (i * WIDTH, 0))
        frames.append(dict(tick=tick, video_frame=tick // 2, seconds=round((tick - filmed[0]) * TICK_SECONDS, 2),
                           label=label, fighters=[dict(name=who, pixel=[round(x - left, 1), round(y - top, 1)])
                                                  for who, (x, y) in zip(names, feet)]))
    sheet.save(FIGURES / f"{name}.jpg", quality=92)
    return dict(image=f"{name}.jpg", frame_width=WIDTH, frame_height=HEIGHT, frames=frames)


def main():
    snapshot = json.loads((REPO / "docs/figures/game-state/snapshot.json").read_bytes())
    assert digest(RUNS / anchor.FILM) == snapshot["video_sha256"]
    entry = next(e for e in load_index("development") if e["games"] == snapshot["checkpoint_games"]
                 and e["setup_id"] == snapshot["fixture"] and e["policy_slot"] == snapshot["policy_slot"])
    game = Game(entry)
    stages = torch.load(RUNS / CHECKPOINTS[0][0], map_location="cpu", weights_only=True)["assets"]["stages"]
    surfaces = edits.floors(stages[game.stage])
    names = [fighter["name"] for fighter in snapshot["fighters"]]

    def title(attack):
        return attack["type"].replace("_", " ")

    mine, theirs = skills.attacks(game, 0), skills.attacks(game, 1)
    landed = [attack for attack in mine if len(attack["hits"])]
    chains = skills.strings(landed, skills.breaks(game))
    chain = max(chains, key=len)  # the first of the longest
    string = strip("string", game, surfaces, [attack["hits"][0] for attack in chain],
                   [f"{title(attack).capitalize()}, {attack['damage']:.0f} damage" for attack in chain], names)
    string.update(attacks=[dict(type=attack["type"], start=attack["start"], first_hit=int(attack["hits"][0]),
                                last_hit=int(attack["hits"][-1]), damage=round(attack["damage"], 1)) for attack in chain],
                  strings_in_game={str(length): count for length, count in sorted(Counter(map(len, chains)).items())})

    faced = skills.threats(game, theirs, mine)
    threat = next(t for t in faced if t["answered"])
    start, end = threat["attack"]["start"], threat["attack"]["end"]
    invulnerable = start + np.flatnonzero(game.dodge_invuln_ms[start:end + 1, 0] > 0)
    apart = np.hypot(game.x[:, 0] - game.x[:, 1], game.y[:, 0] - game.y[:, 1])
    closest = int(invulnerable[apart[invulnerable].argmin()])
    answer = next(attack for attack in landed if start < attack["hits"][0] <= end + skills.ANSWER)
    dodge = strip("dodge", game, surfaces, [start, closest, answer["hits"][0]],
                  [f"{names[1]} starts a {title(threat['attack'])}", f"{names[0]} dodges",
                   f"{names[0]}’s {title(answer)} lands"], names)
    dodge.update(threat=dict(type=threat["attack"]["type"], start=start, end=end, distance=round(threat["distance"])),
                 invulnerable=[int(invulnerable[0]), int(invulnerable[-1])],
                 answer=dict(type=answer["type"], start=answer["start"], first_hit=int(answer["hits"][0]),
                             damage=round(answer["damage"], 1)),
                 threats_in_game=dict(threats=len(faced), dodged=sum(t["dodged"] for t in faced),
                                      hit=sum(t["hit"] for t in faced), answered=sum(t["answered"] for t in faced)))
    out = dict(fixture=entry["setup_id"], policy_slot=entry["policy_slot"], checkpoint_games=entry["games"],
               stage=snapshot["stage"], video_sha256=snapshot["video_sha256"],
               fighters=[dict(name=f["name"], role=f["role"]) for f in snapshot["fighters"]], string=string, dodge=dodge)
    (FIGURES / "strips.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
