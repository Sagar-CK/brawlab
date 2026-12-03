"""Overlay recorded fighters and policy controls on synchronized Boat stage renders."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from brawl_lab.state_render import load
from brawl_lab.state_viewer import BUTTONS, CAMERA_RECT

WIDTH, HEIGHT = 640, 360
BAR = 44
COLORS = ("#ffcb57", "#62dced")
FRAMES_PER_SECOND = "125/4"


def clip(folder, selection, label):
    path = folder / f"{label}-clean"
    audit = json.loads((folder / f"{label}-fidelity.json").read_bytes())
    if len(audit) != 14 or any(pair != [0, None] for pair in audit.values()):
        raise ValueError(f"recorded and replayed fighters differ for {label}")
    header, records = load(ROOT / selection["sources"][label])
    records = records[records["t"] >= header["result"]["match_start"]]
    ids = header["entity_ids"]
    fixture = selection["fixture"]
    policy = fixture["policy_slot"]
    fighters = []
    for slot in (policy, 1 - policy):
        fighters.append({key: records[f"e{ids[slot]}_{header['layout']['aliases'][key]}"]
                         for key in ("x", "y", "life_state", "input_mask", "damage")})
    cameras = {}
    for line in (path / "camera.jsonl").read_text().splitlines():
        row = json.loads(line)
        cameras[row[0]] = row[1 + 4 * CAMERA_RECT:5 + 4 * CAMERA_RECT]
    title = "Imitation" if label == "imitation" else f"PPO · {int(label):,} games"
    font = ImageFont.load_default(size=19)
    small = ImageFont.load_default(size=15)
    decode = ["ffmpeg", "-v", "error", "-i", str(path / "clip.mp4"), "-vf", f"scale={WIDTH}:{HEIGHT}",
              "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    output = folder / f"{label}-positions.mp4"
    encode = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT + BAR}",
              "-r", FRAMES_PER_SECOND, "-i", "pipe:0", "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p",
              "-movflags", "+faststart", str(output)]
    with subprocess.Popen(decode, stdout=subprocess.PIPE) as decoder, subprocess.Popen(encode, stdin=subprocess.PIPE) as encoder:
        for ms in range(selection["start_ms"], selection["end_ms"], 32):
            pixels = decoder.stdout.read(WIDTH * HEIGHT * 3)
            frame = Image.frombytes("RGB", (WIDTH, HEIGHT), pixels)
            canvas = Image.new("RGB", (WIDTH, HEIGHT + BAR), "#121c28")
            canvas.paste(frame, (0, BAR))
            draw = ImageDraw.Draw(canvas)
            tick = ms // 16
            if records["t"][tick] - records["t"][0] != ms:
                raise ValueError(f"missing tick at {ms} ms")
            camera_x, camera_y, camera_w, camera_h = cameras[ms]
            draw.text((13, 10), title, font=font, fill="white")
            for i, fighter in enumerate(fighters):
                color = COLORS[i]
                if fighter["life_state"][tick] == 7:
                    continue
                trail = [(round((fighter["x"][t] - camera_x) / camera_w * WIDTH),
                          round((fighter["y"][t] - camera_y - 80) / camera_h * HEIGHT) + BAR)
                         for t in range(max(0, tick - 16), tick + 1, 2) if fighter["life_state"][t] != 7]
                x, y = trail[-1]
                if len(trail) > 1:
                    draw.line(trail, fill="#142432", width=6)
                    draw.line(trail, fill=color, width=3)
                draw.ellipse((x - 10, y - 10, x + 10, y + 10), fill=color, outline="#162432", width=2)
                draw.text((x, y), "T" if i == 0 else "A", font=small, fill="#121c28", anchor="mm")
            for i, name in enumerate(("Tezca", "Azoth")):
                xpos = (378, 506)[i]
                draw.ellipse((xpos, 18, xpos + 8, 26), fill=COLORS[i])
                damage = fighters[i]["damage"][tick]
                draw.text((xpos + 14, 11), f"{name}  {damage:.0f}", font=font, fill="white")
            mask = int(fighters[0]["input_mask"][tick])
            buttons = " + ".join(b for bit, b in enumerate(BUTTONS) if mask & (1 << bit)) or "No buttons"
            draw.text((14, HEIGHT + BAR - 24), buttons, font=small, fill="white", stroke_width=2, stroke_fill="#17232e")
            encoder.stdin.write(canvas.tobytes())
        if decoder.stdout.read(1):
            raise ValueError("stage clip exceeds the selected window")
        encoder.stdin.close()
        if decoder.wait() or encoder.wait():
            raise RuntimeError("ffmpeg could not finish the clip")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    selection = json.loads((args.folder / "selection.json").read_bytes())
    labels = list(selection["sources"])
    files = [clip(args.folder, selection, label) for label in labels]
    locations = [f"{(i % 2) * WIDTH}_{(i // 2) * (HEIGHT + BAR)}" for i in range(len(files))]
    if len(files) % 2:
        locations[-1] = f"{WIDTH // 2}_{(len(files) // 2) * (HEIGHT + BAR)}"
    grid = f"xstack=inputs={len(files)}:layout={'|'.join(locations)}:fill=black"
    cmd = ["ffmpeg", "-v", "error", "-y"]
    for file in files:
        cmd.extend(["-i", str(file)])
    subprocess.run(cmd + ["-filter_complex", grid, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19",
                          "-movflags", "+faststart", str(HERE / "medium-clips.mp4")], check=True)


if __name__ == "__main__":
    main()
