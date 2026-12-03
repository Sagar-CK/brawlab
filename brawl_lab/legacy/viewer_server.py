"""Local server for the decision viewer pages: an index of every match plus video seeking.

Serves runs/viewer on 127.0.0.1 only. Supports HTTP range requests, which browsers need to seek in the game
videos (Python's built-in server does not).
Usage: python -m brawl_lab.viewer_server [--port 8765] [--root runs/viewer]
"""
from __future__ import annotations

import argparse
import functools
import html
import http.server
import json
import os
import re
from pathlib import Path

CACHE = {}


def summary(page):
    """Who played, where, and how it ended, read from a viewer page's embedded data."""
    mtime = page.stat().st_mtime
    if CACHE.get(page, (None,))[0] == mtime:
        return CACHE[page][1]
    text = page.read_text()
    start = text.index("const D=") + len("const D=")
    data = json.loads(text[start:text.index(";\nconst F=", start)])
    fighters, winners = data["fighters"], data.get("winners") or []
    names = " vs ".join(f["legend"] for f in fighters)
    levels = " vs ".join(f["level"] + (f" as {f['as_level']}" if f.get("as_level") else "") for f in fighters)
    seconds = data["ticks"] * 0.016
    policy = data.get("policy_index")
    if policy is not None:
        result = "won" if fighters[policy]["entity"] in winners else "lost"
    else:
        result = next((f["legend"] + " won" for f in fighters if f["entity"] in winners), "")
    stocks = "–".join(str(max(0, f["stocks"][-1])) for f in fighters)
    info = {"names": names, "levels": levels, "stage": data.get("stage") or "", "result": result, "stocks": stocks,
            "time": f"{int(seconds // 60)}:{int(seconds % 60):02d}", "video": bool(data.get("video")),
            "arena": data.get("kind") == "arena", "step": data.get("step") or (data.get("policy") or {}).get("step")}
    CACHE[page] = (mtime, info)
    return info


def index(root):
    rows = {True: [], False: []}
    for page in sorted(root.rglob("*.html")):
        try:
            s = summary(page)
        except (ValueError, KeyError, OSError):
            continue
        href = html.escape(page.relative_to(root).as_posix())
        rows[s["arena"]].append(
            f'<a class="row" href="{href}"><b>{html.escape(s["names"])}</b><span>{html.escape(s["levels"])}</span>'
            f'<span>{html.escape(s["stage"])}</span><span>{html.escape(s["result"])} {s["stocks"]}</span>'
            f'<span>{s["time"]}</span><span>{"step " + format(int(s["step"]), ",") if s["step"] else ""}</span>'
            f'<span>{"Video" if s["video"] else ""}</span></a>')
    sections = [(title, rows[key]) for title, key in (("Policy vs CPU", True), ("Held-out bot matches", False)) if rows[key]]
    body = "".join(f"<h2>{title}</h2>{''.join(r)}" for title, r in sections) or "<p>No viewer pages yet.</p>"
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="color-scheme" content="light dark">
<title>Brawl Lab matches</title>
<link href="https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600&family=Geist+Mono&display=swap" rel="stylesheet"><style>
:root{{--bg:#fff;--ink:#171717;--muted:#6c6c6c;--line:rgb(0 0 0/.1);--hover:#f0f0f0}}
@media(prefers-color-scheme:dark){{:root{{--bg:#000;--ink:#ededed;--muted:#a3a3a3;--line:rgb(255 255 255/.1);--hover:#1c1c1c}}}}
body{{margin:0;padding:24px;font:400 14px/20px "Geist",-apple-system,BlinkMacSystemFont,sans-serif;color:var(--ink);background:var(--bg);
-webkit-font-smoothing:antialiased;animation:in 220ms cubic-bezier(.22,1,.36,1) both}}
@keyframes in{{from{{filter:blur(4px);opacity:0}}}}
main{{max-width:1080px;margin:0 auto}}
h1{{font-size:20px;line-height:28px;font-weight:600;margin:0 0 24px}}
h2{{font-size:12px;line-height:18px;color:var(--muted);font-weight:500;margin:24px 0 4px}}
.row{{display:grid;grid-template-columns:1.4fr 1.3fr 1.3fr .8fr .4fr .7fr .4fr;gap:12px;align-items:center;height:40px;padding:0 8px;
border-radius:6px;color:inherit;text-decoration:none;box-shadow:inset 0 -1px var(--line);transition:background 150ms cubic-bezier(.2,.8,.2,1)}}
.row:hover{{background:var(--hover);box-shadow:none}}.row b{{font-weight:500}}
.row span{{color:var(--muted);font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
.row span:nth-of-type(4),.row span:nth-of-type(5){{font-family:"Geist Mono",ui-monospace,monospace;font-variant-numeric:tabular-nums}}
@media(prefers-reduced-motion:reduce){{body{{animation:none}}.row{{transition:none}}}}
</style></head><body><main><h1>Brawl Lab matches</h1>{body}</main></body></html>"""


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self):
        if self.path.split("?")[0] in ("/", "/index.html"):
            body = index(Path(self.directory)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        path = Path(self.translate_path(self.path))
        match = re.match(r"bytes=(\d*)-(\d*)$", self.headers.get("Range", ""))
        if not match or not path.is_file():
            return super().do_GET()
        size = path.stat().st_size
        start = int(match.group(1)) if match.group(1) else max(0, size - int(match.group(2) or 0))
        end = min(int(match.group(2)), size - 1) if match.group(1) and match.group(2) else size - 1
        if start >= size:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.end_headers()
            return
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(str(path)))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        with path.open("rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 20, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):  # the browser cancels ranges while seeking
                    return
                left -= len(chunk)

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--root", type=Path, default=Path("runs/viewer"))
    args = parser.parse_args()
    root = args.root.resolve()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port),
                                             functools.partial(Handler, directory=os.fspath(root)))
    print(f"http://127.0.0.1:{args.port}/  (serving {root})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
