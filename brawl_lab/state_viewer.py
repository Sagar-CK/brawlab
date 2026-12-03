"""Decision viewer: one match, tick by tick, with what the state policy expected or chose next.

Two kinds of match:
  * a held-out bot-vs-bot match (collector .npz) plus a checkpoint: the policy's top 3 guesses for each bot's next
    input, next to what the bot pressed;
  * a policy-vs-bot arena match (.json from brawl_lab.state_arena): the probabilities the policy actually played
    with (its .policy.npz), and with --render the real game footage from brawl_lab.state_render, synced by tick.
    Pages with footage switch between the game video and the diagram; renders from the camera-logging copy (A9)
    also get a ring around the AI fighter on the video.
Both show status from brawl_lab.state_fields (airborne, attacking, hitstun, dodge cooldown), keyframes where a
fighter changes its input, and what happened in the next quarter second. The model runs on the CPU.

Usage: python -m brawl_lab.state_viewer CKPT data/state/collector/MATCH.npz --out runs/viewer/NAME.html
       python -m brawl_lab.state_viewer CKPT --test 3 --out-dir runs/viewer      (first 3 test-split matches)
       python -m brawl_lab.state_viewer --arena runs/arena/RUN/matches/M.json [--render runs/arena/render/NAME] \
           --out runs/viewer/arena/NAME.html
       python -m brawl_lab.state_viewer --refresh runs/viewer      (rewrite existing pages with this page template)
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

from .collector_dataset import convert
from .state_fields import extract
from .state_policy import PackedWindows, Policy, features, load_match, views
from .state_stats import LEVELS

BUTTONS = ["Up", "Down", "Left", "Right", "Jump", "Neutral", "Heavy", "Light", "Dodge", "Throw"]
AIRBORNE, ATTACKING, STUNNED, DODGE_WAIT = 1, 2, 4, 8  # bits of the per-tick status value


def predict(model, x, window, stride=32, batch=64):
    """Top-3 next-input classes and probabilities for every tick of one fighter's sequence [T, D].

    Windows end every `stride` ticks; each keeps its last `stride` positions, so every prediction has
    at least window - stride ticks of context (the first window keeps all of its positions)."""
    n = len(x)
    ends = list(range(window - 1, n, stride))
    if ends[-1] != n - 1:
        ends.append(n - 1)
    starts = [0] + [e + 1 for e in ends[:-1]]
    top_c = np.zeros((n, 3), np.int64)
    top_p = np.zeros((n, 3), np.float32)
    with torch.no_grad():
        for i in range(0, len(ends), batch):
            chunk = ends[i:i + batch]
            xb = torch.from_numpy(np.stack([x[e - window + 1:e + 1] for e in chunk]).astype(np.float32))
            p, c = model(xb).softmax(-1).topk(3, dim=-1)
            for j, e in enumerate(chunk):
                start = starts[i + j]
                keep = slice(start - (e - window + 1), window)
                top_c[start:e + 1], top_p[start:e + 1] = c[j, keep].numpy(), p[j, keep].numpy()
    return top_c, top_p


def platforms(x, y, vy, life):
    """Approximate platforms: heights where a fighter stood still vertically for many ticks."""
    still = (life == 0) & (np.abs(vy) < 1e-6) & (np.abs(np.diff(y, prepend=y[:1])) < 1e-6)
    out = []
    ys, xs = np.round(y[still]).astype(int), x[still]
    for level in np.unique(ys):
        pick = xs[ys == level]
        if len(pick) >= 40 and np.percentile(pick, 99) - np.percentile(pick, 1) > 100:
            out.append([float(np.percentile(pick, 1)), float(np.percentile(pick, 99)), int(level)])
    return out


def load_model(checkpoint):
    ckpt = torch.load(checkpoint, map_location="cpu")
    run = ckpt["args"]
    window = int(run["window"])
    model = Policy(74, len(ckpt["vocab"]) + 1, int(run["width"]), int(run["layers"]), window=window)
    model.load_state_dict(ckpt["model"])
    model.eval()
    hours = run.get("train_hours")
    if hours is None and run.get("packed"):
        try:
            hours = round(PackedWindows(Path(run["packed"]) / "train", window, vocab=ckpt["vocab"]).hours, 1)
        except OSError:
            pass
    return model, list(ckpt["vocab"]), window, {"step": ckpt.get("step"), "train_hours": hours}


def build(npz, predictions, extra):
    """Viewer data for one converted match. predictions: {fighter index: (top masks [T, 3], probs [T, 3])}."""
    fields, state, meta = load_match(npz)
    with np.load(npz) as z:
        status_fields = extract(z) if "raw" in z else {}
    order = sorted(meta.get("entities", {}), key=int)
    difficulty = [int(meta.get("difficulty", {}).get(k) or 0) for k in order]
    col = {f: i for i, f in enumerate(fields)}
    s = np.nan_to_num(state)
    fighters, plats = [], []
    for p in range(s.shape[1]):
        fx, fy, fvy, life = (s[:, p, col[k]] for k in ("x", "y", "vy", "life_state"))
        plats += platforms(fx, fy, fvy, life)
        get = lambda k: status_fields[k][:, p] if k in status_fields else np.zeros(len(s))
        status = (AIRBORNE * (get("airborne") != 0) + ATTACKING * (get("in_move") != 0) +
                  STUNNED * (get("stun_state") != 0) + DODGE_WAIT * (get("dodge_wait") != 0)).astype(int)
        fighter = {
            "legend": meta["entities"][order[p]].title(), "entity": int(order[p]),
            "level": LEVELS.get(difficulty[p], str(difficulty[p])),
            "x": np.round(fx).astype(int).tolist(), "y": np.round(fy).astype(int).tolist(),
            "damage": np.round(s[:, p, col["damage"]]).astype(int).tolist(),
            "life": life.astype(int).tolist(), "stocks": s[:, p, col["stocks"]].astype(int).tolist(),
            "mask": (s[:, p, col["input_mask"]].astype(int) & 1023).tolist(), "status": status.tolist(),
            "jumps": get("air_jumps").astype(int).tolist(),
            "dodges": np.flatnonzero(get("dodge_start")).tolist(), "moves": np.flatnonzero(get("move_start")).tolist(),
            "top_m": None, "top_p": None,
        }
        if p in predictions:
            top_m, top_p = predictions[p]
            fighter["top_m"] = np.asarray(top_m)[:, :3].astype(int).reshape(-1).tolist()
            fighter["top_p"] = np.round(np.asarray(top_p)[:, :3].reshape(-1) * 1000).astype(int).tolist()
        fighters.append(fighter)
    return {"stage": meta.get("stage"), "winners": meta.get("winners"), "match": Path(npz).stem, "buttons": BUTTONS,
            "ticks": len(s), "platforms": plats, "fighters": fighters, "video": None, **extra}


def test_match(model, vocab, window, info, npz, stride=32):
    fields, state, meta = load_match(npz)
    order = sorted(meta.get("entities", {}), key=int)
    difficulty = [int(meta.get("difficulty", {}).get(k) or 0) for k in order]
    masks = np.array(vocab + [-1])
    predictions = {}
    for p, (x, _) in enumerate(views(*features(fields, state, difficulty))):
        top_c, top_p = predict(model, x, window, stride)
        predictions[p] = (masks[top_c], top_p)
    return build(npz, predictions, {**info, "kind": "test", "context": [window - stride, window]})


def arena_match(header, render=None):
    """An arena match: converts it, attaches the policy's logged choices and, if given, the rendered video."""
    h = json.loads(Path(header).read_text())
    tmp = Path(tempfile.mkdtemp(prefix="brawl-viewer-"))
    npz, status = convert(Path(header), tmp)
    if npz is None:
        raise SystemExit(f"could not convert {header}: {status}")
    sidecar = Path(str(header)[:-len(".json")] + ".policy.npz")
    predictions, extra = {}, {"kind": "arena"}
    if sidecar.exists():
        with np.load(sidecar) as sc:
            predictions[int(h["policy"]["entity_index"])] = (sc["top_masks"], sc["top_probs"])
            meta = json.loads(str(sc["meta"])) if "meta" in sc else {}
        extra["policy_index"] = int(h["policy"]["entity_index"])
        extra["policy"] = {k: meta.get(k) for k in ("checkpoint", "step", "mode", "as_level", "temperature") if k in meta}
    data = build(npz, predictions, extra)
    if "policy_index" in data:
        f = data["fighters"][data["policy_index"]]
        f["level"] = "Policy"
        f["as_level"] = LEVELS.get(int(data.get("policy", {}).get("as_level") or 0), None)
    shutil.rmtree(tmp, ignore_errors=True)
    if render and (Path(render) / "match.mp4").exists():
        report = json.loads((Path(render) / "report.json").read_text())
        same = report.get("ticks_original") == report.get("ticks_replay") and \
            report.get("kos_original") == report.get("kos_replay")
        if same:  # obscure raw fields can differ run to run; length and every KO tick must agree
            data["video"] = str(Path(render) / "match.mp4")
            data["camera"] = camera(Path(render), data["ticks"])
        else:
            print(f"not attaching {render}: the re-simulated match differs from the original")
    return data


CAMERA_RECT = 0  # which camera.jsonl rectangle is the visible world area (see camera())


def camera(render, ticks):
    """The game camera for every tick, from a render's camera.jsonl (render-only arena copy), or None.

    Each row is [t ms, then x, y, width, height of each logged camera rectangle, ...]. Rectangle CAMERA_RECT is the
    part of the world shown in the frame, so a world position maps to frame pixels by (p - xy) / size * frame size."""
    path = render / "camera.jsonl"
    frames = sorted((render / "frames").glob("*.jpg"))
    if not path.exists() or not frames:
        return None
    from PIL import Image
    with Image.open(frames[0]) as im:
        size = list(im.size)
    rect = np.zeros((ticks, 4))
    for line in path.read_text().splitlines():
        row = json.loads(line)
        k = row[0] // 16
        if 0 <= k < ticks and row[3 + 4 * CAMERA_RECT]:
            rect[k] = row[1 + 4 * CAMERA_RECT:5 + 4 * CAMERA_RECT]
    for k in range(1, ticks):  # carry the last camera over any tick without a frame
        if not rect[k, 2]:
            rect[k] = rect[k - 1]
    return {"frame": size, "rect": np.round(rect).astype(int).reshape(-1).tolist()}


def write(data, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    if data.get("video"):  # the page loads the video from next to itself
        target = out.with_suffix(".mp4")
        shutil.copyfile(data["video"], target)
        data = {**data, "video": target.name}
    out.write_text(PAGE.replace("__DATA__", json.dumps(data, separators=(",", ":"))))


def refresh(root):
    """Rewrite every viewer page under root with the current PAGE, keeping its embedded match data."""
    for page in sorted(Path(root).rglob("*.html")):
        text = page.read_text()
        if "const D=" not in text:
            continue
        start = text.index("const D=") + len("const D=")
        page.write_text(PAGE.replace("__DATA__", text[start:text.index(";\nconst F=", start)]))
        print(page)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument("match", type=Path, nargs="?")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--test", type=int, help="Build pages for the first N matches of the test split")
    parser.add_argument("--manifest", type=Path, default=Path("data/state/collector-manifest.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/viewer"))
    parser.add_argument("--arena", type=Path, help="Arena match header .json (policy vs bot)")
    parser.add_argument("--render", type=Path, help="brawl_lab.state_render output folder for --arena")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--refresh", type=Path, help="Rewrite existing pages under this folder with the current template")
    args = parser.parse_args()
    if args.refresh:
        refresh(args.refresh)
        return
    torch.set_num_threads(args.threads)
    if args.arena:
        out = args.out or args.out_dir / "arena" / f"{args.arena.stem}.html"
        write(arena_match(args.arena, args.render), out)
        print(out)
        return
    model, vocab, window, info = load_model(args.checkpoint)
    matches = [args.match] if args.match else \
        [Path(f) for f in json.loads(args.manifest.read_text())["summary"]["files"]["test"][:args.test]]
    for match in matches:
        out = args.out if args.out and args.match else args.out_dir / f"{match.stem}.html"
        write(test_match(model, vocab, window, info, match), out)
        print(out)


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Brawl Lab decision viewer</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600&family=Geist+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
:root{--n1:#fff;--n2:#fafafa;--n3:#f0f0f0;--n4:#dedede;--n5:#c5c5c5;--n6:#969696;--n7:#6c6c6c;--n10:#171717;
 --ink:var(--n10);--muted:var(--n7);--faint:var(--n6);--line:rgb(0 0 0/.1);--soft:var(--n3);--panel:var(--n2);
 --ok:#16a34a;--bad:#dc2626;--stun-bg:#fee2e2;--stun:#991b1b;--atk-bg:#e0e7ff;--atk:#3730a3;
 --font:"Geist",-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;--mono:"Geist Mono",ui-monospace,SFMono-Regular,Menlo,monospace;
 --ease:cubic-bezier(.2,.8,.2,1);--dur:150ms;--reveal:cubic-bezier(.22,1,.36,1)}
@media(prefers-color-scheme:dark){:root{--n1:#000;--n2:#111;--n3:#1c1c1c;--n4:#2b2b2b;--n5:#505050;--n6:#777;--n7:#a3a3a3;--n10:#ededed;
 --line:rgb(255 255 255/.1);--ok:#4ade80;--bad:#f87171;--stun-bg:#450a0a;--stun:#fca5a5;--atk-bg:#1e1b4b;--atk:#a5b4fc}}
*{box-sizing:border-box}[hidden]{display:none!important}
body{margin:0;font:400 14px/20px var(--font);color:var(--ink);background:var(--n1);-webkit-font-smoothing:antialiased}
header{display:flex;justify-content:space-between;align-items:center;gap:12px;height:48px;padding:0 24px;box-shadow:inset 0 -1px var(--line)}
h1{font-size:14px;line-height:20px;font-weight:600;margin:0}header span{color:var(--muted);font-size:12px;font-variant-numeric:tabular-nums}
main{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:16px;padding:16px 24px 24px;animation:in 220ms var(--reveal) both}
@keyframes in{from{filter:blur(4px);opacity:0}}
.view{position:relative}
#stage,#video{width:100%;aspect-ratio:16/9;border-radius:12px;background:var(--panel);display:block;box-shadow:inset 0 0 0 1px var(--line)}
#video{background:#000;object-fit:contain}
#ring{position:absolute;left:0;top:0;pointer-events:none}
#who{display:flex;justify-content:space-between;margin-top:8px}
#who span{display:inline-flex;align-items:center;gap:6px;height:24px;padding:0 10px;box-shadow:inset 0 0 0 1.5px var(--c);border-radius:999px;font-size:12px;font-weight:500}
#who span::before{content:'';width:6px;height:6px;border-radius:50%;background:var(--c)}
#who .ai{background:var(--c);color:#fff}#who .ai::before{background:#fff}#who .out{opacity:.35}
.side{display:flex;flex-direction:column;gap:8px}
.card{border-radius:12px;padding:12px;cursor:pointer;box-shadow:inset 0 0 0 1px var(--line);transition:box-shadow var(--dur) var(--ease)}
.card:hover{box-shadow:inset 0 0 0 1px var(--n5)}.card.focus{box-shadow:inset 0 0 0 1.5px var(--ink)}
.top{display:flex;justify-content:space-between;align-items:center}.top b{font-weight:600;display:inline-flex;align-items:center;gap:6px}
.top span{color:var(--muted);font-size:12px}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%}
.won{font-size:11px;line-height:16px;font-weight:500;padding:0 6px;border-radius:4px;background:var(--soft);color:var(--muted)}
.vitals{display:flex;justify-content:space-between;align-items:baseline;margin:4px 0 8px}
.dmg{font-size:20px;line-height:28px;font-weight:600;font-variant-numeric:tabular-nums}
.pips{display:flex;gap:4px}.pips i{width:8px;height:8px;border-radius:50%;background:var(--ink)}.pips i.lost{background:none;box-shadow:inset 0 0 0 1.5px var(--n5)}
.status{display:flex;flex-wrap:wrap;gap:4px;min-height:18px;margin-bottom:8px}
.status span{font-size:11px;line-height:18px;font-weight:500;padding:0 6px;border-radius:4px;background:var(--soft);color:var(--ink)}
.status .stun{background:var(--stun-bg);color:var(--stun)}.status .atk{background:var(--atk-bg);color:var(--atk)}
.chips{display:flex;flex-wrap:wrap;gap:4px;margin-bottom:12px}
.chip{font:500 11px/18px var(--font);padding:0 6px;border-radius:4px;color:var(--faint);box-shadow:inset 0 0 0 1px var(--line);transition:background var(--dur) var(--ease),color var(--dur) var(--ease)}
.chip.on{background:var(--ink);color:var(--n1);box-shadow:none}
.pred{display:grid;grid-template-columns:1fr 48px;align-items:center;gap:8px;margin:2px 0;padding:2px;border-radius:6px}
.pred .bar{position:relative;height:20px;border-radius:4px;background:var(--soft);overflow:hidden}
.pred .bar i{position:absolute;inset:0 auto 0 0;background:var(--n4);transition:width var(--dur) var(--ease)}.pred:first-child .bar i{background:var(--n5)}
.pred .bar span{position:relative;padding-left:8px;font-size:12px;line-height:20px}
.pred em{font-size:12px;font-style:normal;font-variant-numeric:tabular-nums;text-align:right;color:var(--muted)}
.pred.hit{box-shadow:inset 0 0 0 1.5px var(--ok)}.pred.extra{display:none}.pred.extra.hit{display:grid}
.next{font-size:12px;line-height:18px;color:var(--muted);min-height:18px;margin-top:6px}
.bottom{grid-column:1/-1}.controls{display:flex;gap:4px;align-items:center;margin-bottom:8px}
button,select{font:500 13px var(--font);height:28px;min-width:28px;padding:0 8px;border:0;border-radius:6px;color:var(--ink);background:none;cursor:pointer;
 display:inline-flex;align-items:center;justify-content:center;gap:6px;box-shadow:inset 0 0 0 1px var(--line);transition:background var(--dur) var(--ease),transform var(--dur) var(--ease)}
button svg{width:16px;height:16px;fill:none;stroke:currentColor;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
button:hover,select:hover{background:var(--soft)}button:active{transform:translateY(1px)}
button.on{background:var(--ink);color:var(--n1);box-shadow:none}
#play{background:var(--ink);color:var(--n1);box-shadow:none;width:36px}#play:hover{opacity:.9}
select{appearance:none;padding:0 24px 0 8px;background:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' fill='none' stroke='%23969696' stroke-width='2' viewBox='0 0 24 24'%3E%3Cpath d='m6 9 6 6 6-6'/%3E%3C/svg%3E") right 6px center no-repeat}
select:hover{background-color:var(--soft)}
button:focus-visible,select:focus-visible,.card:focus-visible{outline:2px solid var(--ink);outline-offset:2px}
.gap{width:8px}
.seg{display:inline-flex;padding:2px;border-radius:8px;background:var(--soft);gap:2px}
.seg button{height:24px;box-shadow:none;color:var(--muted)}.seg button.on{background:var(--n1);color:var(--ink);box-shadow:0 1px 2px rgb(0 0 0/.08),inset 0 0 0 1px var(--line)}
#clock{font:400 12px var(--mono);color:var(--muted);margin-left:auto}
#timeline{width:100%;height:72px;display:block;border-radius:12px;cursor:pointer;box-shadow:inset 0 0 0 1px var(--line)}
@media(max-width:900px){main{grid-template-columns:1fr;padding:16px}header{padding:0 16px}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style></head><body>
<header><h1 id="title"></h1><span id="meta"></span></header>
<main>
<div class="view"><canvas id="stage" width="1280" height="720"></canvas><video id="video" muted playsinline preload="auto" hidden></video><canvas id="ring" hidden></canvas><div id="who" hidden></div></div>
<div class="side" id="side"></div>
<div class="bottom">
 <div class="controls">
  <button id="play" title="Play / pause (Space)" aria-label="Play"></button>
  <span class="gap"></span>
  <button id="prevKey" title="Previous keyframe (Shift+←)" aria-label="Previous keyframe"><svg viewBox="0 0 24 24"><path d="m17 18-6-6 6-6"/><path d="M7 6v12"/></svg></button>
  <button id="back" title="Previous tick (←)" aria-label="Previous tick"><svg viewBox="0 0 24 24"><path d="m15 18-6-6 6-6"/></svg></button>
  <button id="fwd" title="Next tick (→)" aria-label="Next tick"><svg viewBox="0 0 24 24"><path d="m9 18 6-6-6-6"/></svg></button>
  <button id="nextKey" title="Next keyframe (Shift+→)" aria-label="Next keyframe"><svg viewBox="0 0 24 24"><path d="m7 18 6-6-6-6"/><path d="M17 6v12"/></svg></button>
  <span class="gap"></span>
  <select id="speed" title="Speed" aria-label="Speed"><option value="0.1">0.1×</option><option value="0.25">0.25×</option><option value="1" selected>1×</option><option value="4">4×</option></select>
  <button id="misses" title="Step only through keyframes the policy missed">Misses</button>
  <span class="seg" id="views" hidden><button id="viewVideo" title="Game video (V)">Game</button><button id="viewDiagram" title="Diagram (V)">Diagram</button></span>
  <span id="clock"></span>
 </div>
 <canvas id="timeline" width="1600" height="72"></canvas>
</div>
</main>
<script>
const D=__DATA__;
const F=D.fighters, T=D.ticks, colors=['#2563eb','#ea580c'], FPS=62.5;
const AIR=1,ATK=2,STUN=4,DODGE=8;
const $=id=>document.getElementById(id);
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();let C={};
const readColors=()=>{C={ink:css('--ink'),muted:css('--muted'),faint:css('--faint'),soft:css('--panel'),plat:css('--n5'),atk:css('--atk'),bad:css('--bad'),ok:css('--ok')}};readColors();
const PLAY='<svg viewBox="0 0 24 24"><path d="M7 5v14l11-7z" fill="currentColor"/></svg>',PAUSE='<svg viewBox="0 0 24 24"><path d="M8 5v14M16 5v14"/></svg>';
$('play').innerHTML=PLAY;
const label=m=>{if(m<0)return'other';const on=D.buttons.filter((_,i)=>m>>i&1);return on.length?on.join(' + '):'no input'};
const ko=(f,t)=>t>0&&f.life[t-1]===0&&(f.life[t]===3||f.life[t]===7);
const ARENA=D.kind==='arena',CAM_BODY=80,CAM_R=120;  // ring centre above the logged position, and radius, in world units
F.forEach(f=>{f.keys=[];f.right=[];f.has=!!f.top_m;f.dodgeSet=new Set(f.dodges);f.moveSet=new Set(f.moves);
  for(let t=0;t<T-1;t++){f.right.push(f.has&&f.top_m[3*t]===f.mask[t+1]);if(f.mask[t+1]!==f.mask[t])f.keys.push(t)}});
let focus=D.policy_index??0,missesOnly=false,tick=0,playing=false,last=0;
const video=$('video'),hasVideo=!!D.video;let useVideo=false,leftFirst=true;if(ARENA)$('misses').hidden=true;
if(hasVideo){video.src=D.video;$('views').hidden=false}
$('title').innerHTML=F.map((f,i)=>`<span style="color:${colors[i]}">${f.legend}</span>`).join(' vs ');
const stepText=D.step!=null?`step ${D.step.toLocaleString()}`:(D.policy&&D.policy.step!=null?`step ${(+D.policy.step).toLocaleString()}`:null);
$('meta').textContent=[D.stage,stepText,D.train_hours?`${Math.round(D.train_hours)} h`:null].filter(Boolean).join(' · ');
$('side').innerHTML=F.map((f,i)=>`<div class="card" id="card${i}">
 <div class="top"><b><span class="dot" style="background:${colors[i]}"></span>${f.legend}${(D.winners||[]).includes(f.entity)?' <span class="won">Won</span>':''}</b><span>${f.level}${f.as_level?` · as ${f.as_level}`:''}</span></div>
 <div class="vitals"><span class="dmg"></span><span class="pips"></span></div>
 <div class="status"></div>
 <div class="chips">${D.buttons.map(b=>`<span class="chip">${b}</span>`).join('')}</div>
 ${f.has?`<div class="preds">${[0,1,2,3].map(k=>`<div class="pred${k===3?' extra':''}"><div class="bar"><i></i><span></span></div><em></em></div>`).join('')}</div>`:''}
 <div class="next"></div></div>`).join('');
F.forEach((_,i)=>$('card'+i).onclick=()=>{focus=i;draw()});
const xs=[],ys=[];F.forEach(f=>f.x.forEach((x,t)=>{if(f.life[t]===0){xs.push(x);ys.push(f.y[t])}}));
const pct=(a,q)=>{const s=[...a].sort((p,r)=>p-r);return s[Math.floor(q*(s.length-1))]};
let x0=pct(xs,.01)-160,x1=pct(xs,.99)+160,y0=pct(ys,.01)-160,y1=pct(ys,.99)+160;
const cv=$('stage'),cx=cv.getContext('2d');
const scale=Math.min(cv.width/(x1-x0),cv.height/(y1-y0)),ox=(cv.width-(x1-x0)*scale)/2,oy=(cv.height-(y1-y0)*scale)/2;
const X=x=>ox+(x-x0)*scale,Y=y=>oy+(y-y0)*scale;
function effects(i,t){const f=F[i],g=F[1-i],e=Math.min(T-1,t+16),out=[];
  if(f.life[t]!==0)return'';
  for(let k=t+1;k<=e;k++){if(ko(g,k)){out.push('KO');break}if(ko(f,k)){out.push('KO\'d');break}}
  for(let k=t+1;k<=e;k++)if(f.moveSet.has(k)){out.push('attacks');break}
  for(let k=t+1;k<=e;k++)if(f.dodgeSet.has(k)){out.push('dodges');break}
  const dealt=g.damage[e]-g.damage[t],taken=f.damage[e]-f.damage[t],dy=f.y[e]-f.y[t];
  if(dealt>0)out.push(`+${dealt} dealt`);if(taken>0)out.push(`+${taken} taken`);
  if(dy<-60)out.push(`↑ ${-dy}`);else if(dy>60)out.push(`↓ ${dy}`);
  return out.join(' · ')}
function drawStage(){
  cx.clearRect(0,0,cv.width,cv.height);
  cx.strokeStyle=C.plat;cx.lineWidth=4;cx.lineCap='round';
  D.platforms.forEach(([a,b,y])=>{cx.beginPath();cx.moveTo(X(a),Y(y)+3);cx.lineTo(X(b),Y(y)+3);cx.stroke()});
  F.forEach((f,i)=>{if(f.life[tick]===7)return;
    const from=Math.max(0,tick-40);cx.strokeStyle=colors[i]+'55';cx.lineWidth=3;cx.beginPath();
    for(let k=from;k<=tick;k++){const px=X(f.x[k]),py=Y(f.y[k]);k===from?cx.moveTo(px,py):cx.lineTo(px,py)}cx.stroke();
    const px=X(f.x[tick]),py=Y(f.y[tick]),w=100*scale,h=160*scale,st=f.status[tick];
    let recent=-1;for(let k=tick;k>tick-12&&k>=0;k--)if(f.dodgeSet.has(k)){recent=k;break}
    if(recent>=0){cx.strokeStyle=colors[i];cx.lineWidth=2;cx.globalAlpha=1-(tick-recent)/12;cx.beginPath();cx.arc(px,py-h/2,h*.75,0,7);cx.stroke();cx.globalAlpha=1}
    cx.globalAlpha=f.life[tick]===0?1:.3;cx.fillStyle=colors[i];
    cx.beginPath();cx.roundRect(px-w/2,py-h,w,h,6);cx.fill();
    if(st&ATK){cx.strokeStyle='#fff';cx.lineWidth=3;cx.beginPath();cx.roundRect(px-w/2+3,py-h+3,w-6,h-6,4);cx.stroke()}
    if(st&STUN){cx.strokeStyle='#dc2626';cx.lineWidth=3;cx.setLineDash([6,4]);cx.beginPath();cx.roundRect(px-w/2-4,py-h-4,w+8,h+8,8);cx.stroke();cx.setLineDash([])}
    cx.globalAlpha=1;
    if(i===focus&&f.has&&tick<T-1){cx.font='500 18px Geist,ui-sans-serif,system-ui';cx.textAlign='center';cx.fillStyle=C.ink;
      cx.fillText(label(f.top_m[3*tick]),px,py+26)}});
}
function drawTimeline(){
  const tl=$('timeline'),tc=tl.getContext('2d'),W=tl.width,H=tl.height,f=F[focus];tc.clearRect(0,0,W,H);
  tc.fillStyle=C.soft;tc.fillRect(0,0,W,H);
  if(f.has){tc.strokeStyle=C.faint;tc.lineWidth=1;tc.beginPath();const step=Math.max(1,Math.floor(T/W));
    for(let t=0;t<T-1;t+=step){const px=t/T*W,py=H-6-(f.top_p[3*t]/1000)*(H-34);t?tc.lineTo(px,py):tc.moveTo(px,py)}tc.stroke()}
  f.keys.forEach(t=>{if(missesOnly&&f.right[t])return;tc.fillStyle=!f.has||ARENA?'#73737388':f.right[t]?'#16a34a88':'#dc262688';tc.fillRect(t/T*W,2,1.5,12)});
  tc.fillStyle=C.atk;f.moves.forEach(t=>tc.fillRect(t/T*W,17,1.5,6));
  tc.fillStyle=colors[focus];f.dodges.forEach(t=>tc.fillRect(t/T*W,25,1.5,6));
  F.forEach((g,i)=>{for(let t=1;t<T;t++)if(ko(g,t)){const px=t/T*W;tc.fillStyle=colors[1-i];
    tc.beginPath();tc.moveTo(px,H-16);tc.lineTo(px+5,H-11);tc.lineTo(px,H-6);tc.lineTo(px-5,H-11);tc.fill()}});
  tc.fillStyle=C.ink;tc.fillRect(tick/T*W-1,0,2,H);
}
function drawWho(){
  const ai=D.policy_index,dx=F[0].x[tick]-F[1].x[tick],both=F.every(f=>f.life[tick]===0);
  if(both&&Math.abs(dx)>60)leftFirst=dx<0;
  $('who').innerHTML=(leftFirst?[0,1]:[1,0]).map(i=>{const f=F[i];
    return`<span class="${i===ai?'ai':''}${f.life[tick]!==0?' out':''}" style="--c:${colors[i]}">${f.legend} · ${i===ai?'AI':f.level+' bot'}</span>`}).join('')}
function drawRing(){
  const c=$('ring'),cam=D.camera,i=D.policy_index;c.hidden=!(useVideo&&cam&&i!=null);if(c.hidden)return;
  const r=video.getBoundingClientRect(),v=video.parentNode.getBoundingClientRect(),dpr=devicePixelRatio||1;
  Object.assign(c.style,{left:r.left-v.left+'px',top:r.top-v.top+'px',width:r.width+'px',height:r.height+'px'});
  if(c.width!==Math.round(r.width*dpr)||c.height!==Math.round(r.height*dpr)){c.width=Math.round(r.width*dpr);c.height=Math.round(r.height*dpr)}
  const g=c.getContext('2d');g.setTransform(dpr,0,0,dpr,0,0);g.clearRect(0,0,r.width,r.height);
  const f=F[i],k=4*Math.floor(tick),[cx,cy,cw,ch]=cam.rect.slice(k,k+4);if(!cw||f.life[Math.floor(tick)]!==0)return;
  const [fw,fh]=cam.frame,s=Math.min(r.width/fw,r.height/fh),ox=(r.width-fw*s)/2,oy=(r.height-fh*s)/2,u=fh*s/ch;
  const t=Math.floor(tick),px=ox+(f.x[t]-cx)/cw*fw*s,py=oy+(f.y[t]-cy)/ch*fh*s-CAM_BODY*u,R=Math.max(12,CAM_R*u);
  g.lineWidth=5;g.strokeStyle='rgba(255,255,255,.85)';g.beginPath();g.arc(px,py,R,0,7);g.stroke();
  g.lineWidth=3;g.strokeStyle=colors[i];g.beginPath();g.arc(px,py,R,0,7);g.stroke()}
function draw(){
  if(useVideo){drawWho();drawRing()}else drawStage();
  drawTimeline();
  F.forEach((f,i)=>{const card=$('card'+i);card.classList.toggle('focus',i===focus);
    card.querySelector('.dmg').textContent=f.damage[tick];
    card.querySelector('.pips').innerHTML='<i></i>'.repeat(Math.max(0,f.stocks[tick]))+'<i class="lost"></i>'.repeat(Math.max(0,3-f.stocks[tick]));
    const st=f.status[tick],tags=[];
    if(f.life[tick]!==0)tags.push('<span>Out</span>');else{
      if(st&STUN)tags.push('<span class="stun">Hitstun</span>');if(st&ATK)tags.push('<span class="atk">Attacking</span>');
      if(st&AIR)tags.push(`<span>Airborne${f.jumps[tick]?` · ${f.jumps[tick]} jump${f.jumps[tick]>1?'s':''} used`:''}</span>`);
      if(st&DODGE)tags.push('<span>Dodge cooling down</span>')}
    card.querySelector('.status').innerHTML=tags.join('');
    card.querySelectorAll('.chip').forEach((c,b)=>c.classList.toggle('on',!!(f.mask[tick]>>b&1)));
    if(f.has){const nxt=tick<T-1?f.mask[tick+1]:null,top=[0,1,2].map(k=>f.top_m[3*tick+k]),rows=card.querySelectorAll('.pred');
      rows.forEach((r,k)=>{const inTop=k<3,m=inTop?top[k]:nxt,p=inTop?f.top_p[3*tick+k]/10:null;
        r.querySelector('i').style.width=(p??0)+'%';r.querySelector('span').textContent=m==null?'':label(m);
        r.querySelector('em').textContent=p==null?'':p.toFixed(1)+'%';r.classList.toggle('hit',m!=null&&m===nxt&&(inTop||!top.includes(nxt)))})}
    card.querySelector('.next').textContent=tick<T-1?effects(i,tick):''});
  const s=tick/FPS;$('clock').textContent=`${Math.floor(s/60)}:${(s%60).toFixed(2).padStart(5,'0')}`;
}
function seek(t){tick=Math.max(0,Math.min(T-1,Math.round(t)));if(useVideo&&!playing)video.currentTime=(tick+.5)/FPS;
  draw();history.replaceState(null,'',`#t=${tick}&focus=${focus}${hasVideo&&!useVideo?'&view=diagram':''}`)}
function setView(v){const was=playing;if(playing)stop();useVideo=hasVideo&&v==='video';
  video.hidden=$('who').hidden=!useVideo;$('stage').hidden=useVideo;$('ring').hidden=true;
  $('viewVideo').classList.toggle('on',useVideo);$('viewDiagram').classList.toggle('on',!useVideo);
  seek(tick);if(was)$('play').click()}
function jump(dir){const f=F[focus],keys=f.keys.filter(t=>!missesOnly||!f.right[t]);
  const k=dir>0?keys.find(t=>t>tick):[...keys].reverse().find(t=>t<tick);if(k!==undefined)seek(k)}
function loop(now){if(playing){
    if(useVideo){const t=Math.min(T-1,Math.floor(video.currentTime*FPS));if(t!==tick){tick=t;draw()}if(video.ended)stop()}
    else{tick+=(now-last)/1000*FPS*+$('speed').value;last=now;if(tick>=T-1){tick=T-1;stop()}const t=tick;tick=Math.floor(t);draw();tick=t}}
  requestAnimationFrame(loop)}
function stop(){playing=false;$('play').innerHTML=PLAY;$('play').setAttribute('aria-label','Play');if(useVideo)video.pause();tick=Math.floor(tick)}
$('play').onclick=()=>{if(playing){stop();seek(tick);return}playing=true;last=performance.now();$('play').innerHTML=PAUSE;$('play').setAttribute('aria-label','Pause');
  if(useVideo){video.playbackRate=+$('speed').value;video.play()}};
$('speed').onchange=()=>{if(useVideo)video.playbackRate=+$('speed').value};
$('back').onclick=()=>{stop();seek(tick-1)};$('fwd').onclick=()=>{stop();seek(tick+1)};
$('prevKey').onclick=()=>{stop();jump(-1)};$('nextKey').onclick=()=>{stop();jump(1)};
$('misses').onclick=()=>{missesOnly=!missesOnly;$('misses').classList.toggle('on',missesOnly);draw()};
$('viewVideo').onclick=()=>setView('video');$('viewDiagram').onclick=()=>setView('diagram');
$('timeline').onclick=e=>{const r=e.target.getBoundingClientRect();stop();seek((e.clientX-r.left)/r.width*T)};
addEventListener('keydown',e=>{if(e.target.tagName==='SELECT')return;
  if(e.key===' '){e.preventDefault();$('play').click()}
  else if(e.key==='ArrowRight'){e.preventDefault();(e.shiftKey?$('nextKey'):$('fwd')).click()}
  else if(e.key==='ArrowLeft'){e.preventDefault();(e.shiftKey?$('prevKey'):$('back')).click()}
  else if((e.key==='v'||e.key==='V')&&hasVideo)setView(useVideo?'diagram':'video')});
const hash=new URLSearchParams(location.hash.slice(1));if(hash.has('focus'))focus=+hash.get('focus');
tick=+(hash.get('t')||0);if(hasVideo)setView(hash.get('view')==='diagram'?'diagram':'video');else seek(tick);addEventListener('resize',()=>{if(useVideo)drawRing()});matchMedia('(prefers-color-scheme: dark)').addEventListener('change',()=>{readColors();draw()});requestAnimationFrame(loop);
</script></body></html>
"""


if __name__ == "__main__":
    main()
