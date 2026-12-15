"""Build every figure in the paper from the published per-game tables.

Each figure is written as standalone pgfplots code into figures/tex/ using the shared styles in
figures/style.tex, compiled with tectonic into a cropped vector PDF in figures/pdf/, and optionally
rendered to PNG in figures/png/ for the README.

Run from the repository root:
    uv run --no-project --with numpy python figures/build.py
    uv run --no-project --with numpy --with pymupdf python figures/build.py --png
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import shutil
import statistics
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RESULTS = REPO / "analysis" / "results"
REPLAY_DIR = RESULTS / "replay-metrics"
BANK_DIR = RESULTS / "checkpoint-bank"
COVERAGE_DIR = RESULTS / "state-coverage"
DATA_DIR = HERE / "data"

TICK_MS = 16
BOTS = ("Dummy", "Weak", "Easy", "Medium", "Hard", "Extreme", "Chosen")
HARD = ("Hard", "Extreme", "Chosen")
BANK, PILOT, DEVELOPMENT = "700-game bank", "width pilot", "development"
IMITATION, TEACHER = "w256-h32-entity-s101-4h", "chosen-reference"
REFERENCE = "Chosen reference"
LEVELS = {"1": "Dummy", "3": "Weak", "4": "Easy", "5": "Medium", "6": "Hard", "7": "Extreme", "8": "Chosen"}
ATTACKS = {
    "neutral_light": "Neutral light", "side_light": "Side light", "down_light": "Down light",
    "neutral_air": "Neutral air", "side_air": "Side air", "down_air": "Down air",
    "recovery": "Recovery", "ground_pound": "Ground pound", "signature": "Signature",
}
CHECKPOINTS = (
    (IMITATION, "Imitation"), ("ppo32", "PPO 32"), ("ppo128", "PPO 128"), ("ppo256", "PPO 256"),
    ("ppo512", "PPO 512"), ("ppo1024", "PPO 1,024"), ("ppo2048", "PPO 2,048"),
    ("ppo3072", "PPO 3,072"), ("ppo4096", "PPO 4,096"), None,
    ("selfplay256", "Self-play 256"), ("selfplay512", "Self-play 512"),
)
VARIANTS = (
    (IMITATION, "Imitation"), ("w256-h32-entity-s101-6h", "6 hours"),
    ("w256-h32-entity-s101-8h", "8 hours"), ("w256-h32-entity-s101-success-4h", "Success weighting"),
    ("w256-h32-entity-s101-4h-loose-weapons", "Loose weapons hidden"),
    ("w256-h32-entity-s101-4h-opponent-buttons", "Opponent buttons hidden"), None,
    ("w256-h32-s101-4h", "No entity attention"), ("w256-s101-4h", "64-tick history"),
    ("w512-s101-4h", "Width 512"),
)
FRESH = ((("fresh Chosen", "ppo2048"), "PPO 2,048"), (("fresh Chosen", "ppo4096"), "PPO 4,096"))
SELFPLAY = (("ppo4096", "PPO 4,096"), ("selfplay256", "Self-play 256"), ("selfplay512", "Self-play 512"))
DUELS = {"selfplay256": ("fresh duel 256", "selfplay256"), "selfplay512": ("fresh duel 512", "selfplay512")}
STAGES = {
    "SmallBlackguard": "Blackguard Keep", "SmallBrawlhaven": "Brawlhaven",
    "SmallDragon": "Shadowscar Landing", "SmallEnigma": "Enigma",
    "SmallFangwild": "Fangwild", "SmallFortress": "Mammoth Fortress",
    "SmallGalvanPrime": "Galvan Prime", "SmallGreatHall": "Great Hall",
    "SmallKingsPass": "Kings Pass", "SmallRefineryDoors": "Theed Generator",
    "SmallSeven": "Wasteland", "SmallStadium": "Thundergard Stadium",
    "SmallTemple": "Grumpy Temple",
}

PITCH = 0.2
KEY = 0.25
TALL, SHORT = 0.27, 0.15
MARGINS = ((3, "won3"), (2, "won2"), (1, "won1"), (0, None), (-1, "lost1"), (-2, "lost2"), (-3, "lost3"))
PREAMBLE = r"""\documentclass{article}
\usepackage[final,nonatbib]{neurips_2026}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{amsmath,amssymb}
\usepackage{pgfplots}
\usetikzlibrary{arrows.meta}
\usepgfplotslibrary{groupplots}
\pgfplotsset{compat=1.18}
\usepackage[active,tightpage]{preview}
\PreviewEnvironment{tikzpicture}
\setlength\PreviewBorder{0pt}
\input{style.tex}
\begin{document}
"""


def read_gz_csv(path: Path):
    with gzip.open(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def load_replay():
    """Return games of each (suite, policy) joined with per-game event counts."""
    events = {row["recording"]: row for row in read_gz_csv(REPLAY_DIR / "study-events.csv.gz")}
    games = defaultdict(list)
    for row in read_gz_csv(REPLAY_DIR / "games.csv.gz"):
        margin = int(row["stock_margin"])
        if (margin > 0) != (row["outcome"] == "win") or (margin < 0) != (row["outcome"] == "loss"):
            raise ValueError(f"Lives margin disagrees with result in {row['recording']}")
        counted = events.pop(row["recording"])
        if counted["slot"] != row["slot"]:
            raise ValueError(f"Events of {row['recording']} are for the other fighter")
        games[row["suite"], row["policy"]].append(row | counted)
    if events:
        raise ValueError(f"{len(events)} event rows have no matching game")
    shared = {(row["setup_id"], row["slot"]) for row in games[DEVELOPMENT, IMITATION]}
    for policy in ("w256-s101-4h", "w512-s101-4h"):
        games[DEVELOPMENT, policy] = [
            row for row in games["width confirmation", policy] if (row["setup_id"], row["slot"]) in shared
        ]
    for policy, _ in filter(None, CHECKPOINTS + VARIANTS):
        if {(row["setup_id"], row["slot"]) for row in games[DEVELOPMENT, policy]} != shared or len(shared) != 70:
            raise ValueError(f"Expected the 70 development games for {policy}")
    for source in ((BANK, IMITATION), (BANK, "ppo2048"), (BANK, "ppo4096"), (PILOT, TEACHER)):
        if Counter(row["opponent"] for row in games[source]) != dict.fromkeys(BOTS, 100):
            raise ValueError(f"Expected 100 games per bot for {source}")
    for source in (*(source for source, _ in FRESH), *DUELS.values()):
        if len(games[source]) != 100:
            raise ValueError(f"Expected 100 fresh games for {source}")
    return games


def mean(rows, column):
    return statistics.mean(float(row[column]) for row in rows)


def against(rows, bot):
    return [row for row in rows if row["opponent"] == bot]


def total(rows, column):
    return sum(float(row[column]) for row in rows)


def attack_shares(rows):
    counts = {name: total(rows, name) for name in (*ATTACKS, "other")}
    whole = sum(counts.values())
    return {name: 100 * count / whole for name, count in counts.items()}


def variety(rows):
    shares = [share / 100 for share in attack_shares(rows).values() if share]
    return math.exp(-sum(share * math.log(share) for share in shares))


def pickups(rows):
    return 100 * total(rows, "weapon_pickups") / total(rows, "weapon_visits")


def layout(rows):
    entries, ys, y = [], [], 0
    for row in rows:
        if row is None:
            y += 0.45
        else:
            entries.append(row)
            ys.append(y)
            y += 1
    return entries, ys


def num(value, digits=3):
    text = f"{float(value):.{digits}f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def label(value):
    if isinstance(value, str):
        return value
    return "$" + (f"{value:,}" if isinstance(value, int) else num(value)).replace(",", "{,}") + "$"


def ticks(side, values, labels=None):
    return [
        f"{side}tick={{" + ",".join(num(value) for value in values) + "}",
        f"{side}ticklabels={{" + ",".join(label(text) for text in (labels or values)) + "}",
    ]


def span(side, low, high):
    return [f"{side}min={num(low)}", f"{side}max={num(high)}"]


def axis(left, width, height, options, body):
    head = [
        "paper", f"at={{({num(left)}in,0in)}}", "anchor=south west",
        f"width={num(width)}in", f"height={num(height)}in", *options,
    ]
    return "\\begin{axis}[\n  " + ",\n  ".join(head) + ",\n]\n" + "\n".join(body) + "\n\\end{axis}"


def lefts(widths, gaps):
    gaps = [gaps] * (len(widths) - 1) if isinstance(gaps, (int, float)) else list(gaps)
    edges = [0.0]
    for width, gap in zip(widths, gaps):
        edges.append(edges[-1] + width + gap)
    return edges


def positions(rows):
    entries, downs = layout(rows)
    return entries, [downs[-1] - down + 1 for down in downs]


def row_options(names, ys, show):
    order = sorted(range(len(ys)), key=lambda index: ys[index])
    return [
        "rows", "ymin=0.4", f"ymax={num(max(ys) + 0.6)}",
        "ytick={" + ",".join(num(ys[index]) for index in order) + "}",
        "yticklabels={" + (",".join("{" + names[index] + "}" for index in order) if show else "") + "}",
    ]


def tall(ys, pitch=PITCH):
    return pitch * (max(ys) + 0.2)


def points(style, pairs):
    return f"\\addplot[{style}] coordinates {{" + " ".join(f"({num(x)},{num(y)})" for x, y in pairs) + "};"


def links(spans):
    return (
        "\\addplot[link] coordinates {"
        + " (nan,nan) ".join(f"({num(a)},{num(y)})({num(b)},{num(y)})" for a, b, y in spans)
        + "};"
    )


def key(entries, center, left, width, height, lift=KEY):
    where = f"legend style={{at={{({num((center - left) / width)},{num(1 + lift / height)})}}}}"
    return [where], [f"\\addlegendimage{{{style}}}\\addlegendentry{{{name}}}" for name, style in entries]


def score_key(center, height):
    return f"\\node[anchor=south, font=\\footnotesize, inner sep=3pt] at ({num(center)}in,{num(height + KEY)}in) {{\\scorekey}};"


def bars(groups, ys, unit=1):
    lines = []
    for y, games in zip(ys, groups):
        counts, left = Counter(int(row["stock_margin"]) for row in games), 0
        scale = 100 / len(games) if unit is None and games else unit
        for margin, color in MARGINS:
            wide = counts[margin] * scale
            if wide:
                half = TALL if margin > 0 else SHORT
                lines.append(
                    f"\\path[{f'seg, fill={color}' if color else 'tie'}] (axis cs:{num(left)},{num(y - half)}) "
                    f"rectangle (axis cs:{num(left + wide)},{num(y + half)});"
                )
            left += wide
    return lines + ["\\addplot[draw=none, forget plot] coordinates {(0,1)};"]


def score_panel(left, width, height, names, ys, show, title, total_games, groups, unit=1, xlabel=None):
    middle = total_games / 2
    options = [
        *row_options(names, ys, show), "xmajorgrids=false", f"title={{{title}}}",
        f"xlabel={{{xlabel or f'Games (of {total_games})'}}}", *span("x", 0, total_games),
        *ticks("x", (0, int(middle) if middle == int(middle) else middle, total_games)),
    ]
    return axis(left, width, height, options, bars(groups, ys, unit))


def zero(ys):
    return f"\\draw[gray, line width=0.5pt] (axis cs:0,0.4) -- (axis cs:0,{num(max(ys) + 0.6)});"


def mark_of(name):
    return "imi" if name == "Imitation" else "ref" if name == REFERENCE else "self" if name.startswith("Self-play") else "ppo"


def row_marks(names, ys, values):
    return [points(f"{mark_of(name)}, forget plot", [(value, y)]) for name, y, value in zip(names, ys, values)]


def won(games, bots=BOTS):
    return sum(row["outcome"] == "win" for row in games if row["opponent"] in bots)


def reference_development(games):
    shared = {(row["setup_id"], row["slot"]) for row in games[DEVELOPMENT, IMITATION]}
    played = [row for row in games[PILOT, TEACHER] if (row["setup_id"], row["slot"]) in shared]
    if len(played) != 70 or {(row["setup_id"], row["slot"]) for row in played} != shared:
        raise ValueError("Expected the Chosen reference on each of the 70 development games")
    return played


def development(games, listed):
    entries, ys = positions(listed + (None, (None, REFERENCE)))
    groups = [games[DEVELOPMENT, policy] if policy else reference_development(games) for policy, _ in entries]
    return [name for _, name in entries], ys, groups


def test_games(games):
    """The 700 test games of all six policies, verified against the audited bank receipt."""
    raw = (BANK_DIR / "matches.csv").read_bytes()
    receipt = json.loads((BANK_DIR / "audit-receipt.json").read_text())
    if hashlib.sha256(raw).hexdigest() != receipt["matches_sha256"] or not receipt["assertions"]:
        raise ValueError("analysis/results/checkpoint-bank/matches.csv does not match audit-receipt.json")
    played = defaultdict(list)
    for row in csv.DictReader(raw.decode().splitlines()):
        row["opponent"], row["slot"] = LEVELS[row["level"]], row["policy_slot"]
        margin = int(row["stock_margin"])
        if (margin > 0) != (row["outcome"] == "win") or (margin < 0) != (row["outcome"] == "loss"):
            raise ValueError(f"Lives margin disagrees with result of {row['arm']} on {row['setup_id']}")
        played[row["arm"]].append(row)
    fixtures = {(row["setup_id"], row["slot"]) for row in played["imitation"]}
    for policy, rows_ in played.items():
        if (
            len(rows_) != 700
            or {(row["setup_id"], row["slot"]) for row in rows_} != fixtures
            or Counter(row["opponent"] for row in rows_) != dict.fromkeys(BOTS, 100)
        ):
            raise ValueError(f"Expected the same 700 test games for {policy}")
    for policy, earlier in (("imitation", IMITATION), ("ppo2048", "ppo2048"), ("ppo4096", "ppo4096")):
        known = {
            (row["setup_id"], row["slot"]): (row["opponent"], row["outcome"], int(row["stock_margin"]))
            for row in games[BANK, earlier]
        }
        if known != {
            (row["setup_id"], row["slot"]): (row["opponent"], row["outcome"], int(row["stock_margin"]))
            for row in played[policy]
        }:
            raise ValueError(f"Test games of {policy} differ from replay-metrics tables")
    if set(played) != {"imitation", "ppo2048", "ppo3072", "ppo4096", "selfplay256", "selfplay512"}:
        raise ValueError(f"Expected six policies, found {sorted(played)}")
    return played


def ladder(games, tests):
    """Figure 1. Imitation and PPO 4,096 against each bot on the 700 test games, with the Chosen reference."""
    ys = list(range(len(BOTS), 0, -1))
    width, height = 1.3, 1.45
    edges = lefts([width] * 3, 0.3)
    sources = (tests["imitation"], tests["ppo4096"], games[PILOT, TEACHER])
    panels = []
    specs = (
        ("(a) Games won", "Games won (of 100)", (-4, 104), (0, 25, 50, 75, 100), None,
         lambda rows: sum(row["outcome"] == "win" for row in rows)),
        ("(b) Lives", "Lives taken $-$ lost per game", (-3.3, 3.3), (-3, -2, -1, 0, 1, 2, 3),
         ("$-3$", "", "", "$0$", "", "", "$3$"), lambda rows: mean(rows, "stock_margin")),
        ("(c) Damage", "Damage dealt $-$ taken per game", (-560, 560), (-500, -250, 0, 250, 500),
         ("$-500$", "", "$0$", "", "$500$"), lambda rows: mean(rows, "net_damage")),
    )
    for index, (left, (title, xlabel, xlim, xticks, xlabels, value)) in enumerate(zip(edges, specs)):
        before, after, bot = ([value(against(src, name)) for name in BOTS] for src in sources)
        options = [
            *row_options(BOTS, ys, not index), f"title={{{title}}}", f"xlabel={{{xlabel}}}",
            *span("x", *xlim), *ticks("x", xticks, xlabels),
        ]
        body = []
        if index > 0:
            body.append(zero(ys))
        body += [
            links(zip(before, after, ys)),
            points("ref, forget plot", zip(bot, ys)),
            points("imi, forget plot", zip(before, ys)),
            points("ppo, forget plot", zip(after, ys)),
        ]
        if index == 1:
            where, images = key(
                (("Imitation", "imi"), ("PPO 4{,}096", "ppo"), (REFERENCE, "ref")),
                (edges[-1] + width) / 2, left, width, height,
            )
            options, body = options + where, body + images
        panels.append(axis(left, width, height, options, body))
    return "\n".join(panels)


def progress(games):
    """Figure 2. Training reward and development wins against Hard, Extreme, and Chosen."""
    with (DATA_DIR / "training-returns.csv").open() as handle:
        reward = [
            (int(row["training_games"]), float(row["trailing_128_mean"]))
            for row in csv.DictReader(handle) if row["trailing_128_mean"]
        ]
    played = (0, 32, 128, 256, 512, 1024, 2048, 3072, 4096)
    wins = [won(games[DEVELOPMENT, f"ppo{count}" if count else IMITATION], HARD) for count in played]
    later = [won(games[DEVELOPMENT, policy], HARD) for policy in ("selfplay256", "selfplay512")]
    bot = won(reference_development(games), HARD)
    if (wins, later, bot) != ([0, 1, 1, 5, 10, 20, 27, 28, 27], [29, 27], 21):
        raise ValueError(f"Development wins changed: {wins}, {later}, {bot}")
    height, xs = 1.3, (-150, 4250)
    a, b, c = lefts((1.66, 1.66, 0.62), (0.66, 0.1))
    games_axis = ["xlabel={PPO training games}", *span("x", *xs), *ticks("x", (0, 1024, 2048, 3072, 4096))]
    score = [*span("y", -1.8, 32), *ticks("y", (0, 10, 20, 30))]
    line = f"\\draw[black, line width=0.9pt] (axis cs:{{}},{bot}) -- (axis cs:{{}},{bot});"
    return "\n".join((
        axis(a, 1.66, height, ["curve", "title={(a) Training reward}", "ylabel={Mean reward per game}", *games_axis,
                               *span("y", -5, 7.4), *ticks("y", (-4, 0, 4))],
             [points("ppoblue, line width=0.9pt", reward)]),
        axis(b, 1.66, height, ["curve", "title={(b) Wins against Hard, Extreme and Chosen}", "ylabel={Games won (of 30)}",
                               *games_axis, *score],
             [line.format(*xs),
              f"\\node[anchor=north east, font=\\footnotesize, inner sep=2pt] at (axis cs:{xs[1]},{bot}) {{{REFERENCE}}};",
              points("linkgray, line width=1.2pt, forget plot", zip(played, wins)), points("ppo", zip(played, wins))]),
        axis(c, 0.62, height, ["curve", "xlabel={Self-play games}", *span("x", 0.3, 2.7),
                               *ticks("x", (1, 2), (256, 512)), *score, "yticklabels={}",
                               "y axis line style={draw=none}", "ytick style={draw=none}"],
             [line.format(0.3, 2.7), points("linkgray, line width=1.2pt, forget plot", zip((1, 2), later)),
              points("self", zip((1, 2), later))]),
    ))


def scores_bots(games):
    ys = list(range(len(BOTS), 0, -1))
    width, height = 1.0, tall(ys)
    edges = lefts([width] * 4, 0.23)
    panels = [
        score_panel(left, width, height, BOTS, ys, not index, f"({'abcd'[index]}) {name}", 100,
                    [against(games[source], bot) for bot in BOTS])
        for index, (left, (name, source)) in enumerate(zip(edges, (
            (REFERENCE, (PILOT, TEACHER)), ("Imitation", (BANK, IMITATION)),
            ("PPO 2,048", (BANK, "ppo2048")), ("PPO 4,096", (BANK, "ppo4096")),
        )))
    ]
    return "\n".join((*panels, score_key((edges[-1] + width) / 2, height)))


def measures_bots(games):
    ys = list(range(len(BOTS), 0, -1))
    width, height = 1.02, tall(ys)
    edges = lefts([width] * 4, 0.2)
    sources = ((BANK, IMITATION), (BANK, "ppo4096"), (PILOT, TEACHER))
    panels = []
    for index, (left, (title, xlabel, xlim, xticks, value)) in enumerate(zip(edges, (
        ("Clean wins", "Games (of 100)", (-6, 106), (0, 50, 100), lambda rows: total(rows, "clean_win")),
        ("Game length", "Seconds", (-20, 340), (0, 150, 300), lambda rows: mean(rows, "seconds")),
        ("Damage dealt", "Per game", (-40, 680), (0, 300, 600), lambda rows: mean(rows, "damage_dealt")),
        ("Damage taken", "Per game", (-40, 680), (0, 300, 600), lambda rows: mean(rows, "damage_taken")),
    ))):
        before, after, bot = ([value(against(games[source], name)) for name in BOTS] for source in sources)
        options = [*row_options(BOTS, ys, not index), f"title={{({'abcd'[index]}) {title}}}", f"xlabel={{{xlabel}}}",
                   *span("x", *xlim), *ticks("x", xticks)]
        body = [links(zip(before, after, ys)), points("ref, forget plot", zip(bot, ys)),
                points("imi, forget plot", zip(before, ys)), points("ppo, forget plot", zip(after, ys))]
        if not index:
            where, images = key((("Imitation", "imi"), ("PPO 4,096", "ppo"), (REFERENCE, "ref")),
                                (edges[-1] + width) / 2, left, width, height)
            options, body = options + where, body + images
        panels.append(axis(left, width, height, options, body))
    return "\n".join(panels)


def scores_stages(games):
    def on(policy, stage):
        return [row for row in games[BANK, policy] if row["stage"] == stage]
    order = sorted(STAGES, key=lambda stage: (-mean(on("ppo4096", stage), "win"), STAGES[stage]))
    names = [f"{STAGES[stage]}\\hspace{{5pt}}\\textcolor{{black!55}}{{{len(on(IMITATION, stage))}}}" for stage in order]
    ys = list(range(len(order), 0, -1))
    width, height = 1.15, tall(ys, 0.17)
    edges = lefts([width] * 3, 0.2)
    panels = [
        score_panel(left, width, height, names, ys, not index, f"({'abc'[index]}) {name}", 100,
                    [on(policy, stage) for stage in order], None, "\\% of the stage's games")
        for index, (left, (name, policy)) in enumerate(zip(edges, (
            ("Imitation", IMITATION), ("PPO 2,048", "ppo2048"), ("PPO 4,096", "ppo4096"),
        )))
    ]
    return "\n".join((*panels, score_key((edges[-1] + width) / 2, height)))


def fresh(games):
    groups = [games[source] for source, _ in FRESH]
    names, ys = [name for _, name in FRESH], [2, 1]
    height = tall(ys)
    a, b, c = lefts((1.9, 1.05, 1.05), 0.22)
    dots = [
        axis(left, 1.05, height, [*row_options(names, ys, False), f"title={{{title}}}", f"xlabel={{{xlabel}}}",
                                  *span("x", *xlim), *ticks("x", xticks)],
             row_marks(names, ys, [mean(group, column) for group in groups]))
        for left, title, xlabel, xlim, xticks, column in (
            (b, "(b) Damage taken", "Per game", (220, 420), (250, 325, 400), "damage_taken"),
            (c, "(c) Game length", "Seconds", (130, 230), (150, 180, 210), "seconds"),
        )
    ]
    return "\n".join((score_panel(a, 1.9, height, names, ys, True, "(a) Final score", 100, groups), *dots,
                      score_key((c + 1.05) / 2, height)))


def training(games):
    played = sorted(games["bot training", "PPO"], key=lambda row: int(row["round"]))
    played += sorted(games["frozen opponent training", "selfplay"], key=lambda row: int(row["round"]))
    if len(played) != 4608:
        raise ValueError(f"Expected 4,608 training games, found {len(played)}")
    groups = [played[start:start + 128] for start in range(0, len(played), 128)]
    centers = [128 * index + 64 for index in range(len(groups))]
    parts = (slice(0, 32), slice(32, 34), slice(34, 36))
    height = 1.2
    a, b, c = lefts((1.6, 1.0, 1.0), (0.62, 0.62))
    games_axis = ["xlabel={Training games}", *span("x", 0, 4608), *ticks("x", (0, 2048, 4096))]

    def split(top):
        return f"\\draw[black!70, line width=0.5pt] (axis cs:4096,0) -- (axis cs:4096,{num(top)});"

    columns, step = [], []
    for index, group in enumerate(groups):
        counts, floor = Counter(int(row["stock_margin"]) for row in group), 0
        for margin, color in MARGINS:
            if counts[margin] and color:
                columns.append(
                    f"\\path[fill={color}, draw={color}, line width=0.15pt] (axis cs:{128 * index},{floor}) "
                    f"rectangle (axis cs:{128 * index + 128},{floor + counts[margin]});"
                )
            floor += counts[margin]
        wins = sum(counts[margin] for margin in (1, 2, 3))
        step += [(128 * index, wins), (128 * index + 128, wins)]

    def curve(column):
        values = [mean(group, column) for group in groups]
        return " (nan,nan) ".join(
            " ".join(f"({centers[index]},{num(values[index], 2)})" for index in range(part.start, part.stop))
            for part in parts
        )

    return "\n".join((
        axis(a, 1.6, height, ["title={(a) Final score}", "ylabel={Games (of 128)}", *games_axis, *span("y", 0, 128),
                              *ticks("y", (0, 64, 128)), "clip=false"],
             [*columns, points("black, line width=0.5pt, forget plot", step), split(128),
              "\\node[anchor=south, font=\\footnotesize, inner sep=2pt] at (axis cs:4352,128) {self-play};",
              "\\addplot[draw=none, forget plot] coordinates {(0,1)};"]),
        axis(b, 1.0, height, ["curve", "title={(b) Damage}", "ylabel={Per game}", *games_axis, *span("y", 0, 700),
                              *ticks("y", (0, 300, 600))],
             [split(700), f"\\addplot[black!65, line width=0.8pt, densely dashed] coordinates {{{curve('damage_taken')}}};",
              f"\\addplot[ppoblue, line width=0.9pt] coordinates {{{curve('damage_dealt')}}};",
              "\\node[font=\\footnotesize, text=ppoblue] at (axis cs:2300,668) {dealt};",
              "\\node[font=\\footnotesize, text=black!75] at (axis cs:2300,150) {taken};"]),
        axis(c, 1.0, height, ["curve", "title={(c) Game length}", "ylabel={Seconds}", *games_axis, *span("y", 0, 260),
                              *ticks("y", (0, 100, 200))],
             [split(260), f"\\addplot[ppoblue, line width=0.9pt] coordinates {{{curve('seconds')}}};"]),
        score_key((c + 1.0) / 2, height),
    ))


def policies(games, listed, widths, damage, third):
    names, ys, groups = development(games, listed)
    height = tall(ys, 0.17)
    a, b, c = lefts(widths, 0.2)
    title, xlabel, xlim, xticks, value = third
    return "\n".join((
        score_panel(a, widths[0], height, names, ys, True, "(a) Final score", 70, groups),
        axis(b, widths[1], height, [*row_options(names, ys, False), "title={(b) Damage}", "xlabel={Dealt $-$ taken per game}",
                                    *span("x", *damage[0]), *ticks("x", damage[1])],
             [zero(ys), *row_marks(names, ys, [mean(group, "net_damage") for group in groups])]),
        axis(c, widths[2], height, [*row_options(names, ys, False), f"title={{(c) {title}}}", f"xlabel={{{xlabel}}}",
                                    *span("x", *xlim), *ticks("x", xticks)],
             row_marks(names, ys, [value(group) for group in groups])),
        score_key((c + widths[2]) / 2, height),
    ))


def selfplay(games, tests):
    names, ys = [name for _, name in SELFPLAY], [3, 2, 1]
    widths, height = (0.9, 1.26, 0.9, 0.9), tall(ys)
    edges = lefts(widths, 0.2)
    panels = []
    for index, (left, width, (title, total_games, played)) in enumerate(zip(edges, widths, (
        ("Predecessor", 100, lambda policy: games[DUELS[policy]] if policy in DUELS else []),
        ("All test games", 700, lambda policy: tests[policy]),
        ("Chosen", 100, lambda policy: against(tests[policy], "Chosen")),
        ("Dummy", 100, lambda policy: against(tests[policy], "Dummy")),
    ))):
        groups = [played(policy) for policy, _ in SELFPLAY]
        if index and any(len(group) != total_games for group in groups):
            raise ValueError(f"Expected {total_games} games per policy in panel {title}")
        panels.append(score_panel(left, width, height, names, ys, not index, f"({'abcd'[index]}) {title}", total_games, groups))
    rng = np.random.default_rng(101)
    marks = ["\\draw[black!70, line width=0.5pt] (axis cs:50,0.55) -- (axis cs:50,2.45);"]
    for (policy, _), y in zip(SELFPLAY, ys):
        if policy in DUELS:
            setups = Counter()
            for row in games[DUELS[policy]]:
                setups[row["setup_id"]] += float(row["match_points"])
            scores = np.array([setups[setup] for setup in sorted(setups)])
            if len(scores) != 50:
                raise ValueError(f"Expected 50 setups in the duel of {policy}")
            low, high = np.quantile(scores[rng.integers(50, size=(50000, 50))].sum(axis=1), [0.025, 0.975])
            marks.append(
                f"\\draw[black, line width=0.7pt] (axis cs:{num(low)},{y}) -- (axis cs:{num(high)},{y}) "
                f"(axis cs:{num(low)},{y - 0.1}) -- (axis cs:{num(low)},{y + 0.1}) "
                f"(axis cs:{num(high)},{y - 0.1}) -- (axis cs:{num(high)},{y + 0.1});"
            )
    panels[0] = panels[0].replace("\\addplot[draw=none", "\n".join(marks) + "\n\\addplot[draw=none")
    return "\n".join((*panels, score_key((edges[-1] + widths[-1]) / 2, height)))


def attack_mix(games):
    before, after, bot = (
        attack_shares(games[source])
        for source in ((BANK, IMITATION), (BANK, "ppo4096"), (PILOT, TEACHER))
    )
    order = sorted(ATTACKS, key=lambda name: -after[name])
    names, ys = [ATTACKS[name] for name in order], list(range(len(order), 0, -1))
    width, height = 2.6, tall(ys, 0.17)
    where, images = key((("Imitation", "imi"), ("PPO 4,096", "ppo"), (REFERENCE, "ref")), width / 2, 0, width, height, 0.04)
    return axis(
        0, width, height,
        [*row_options(names, ys, True), "xlabel={\\% of the fighter's attacks}", *span("x", -2, 42),
         *ticks("x", (0, 10, 20, 30, 40)), *where],
        [
            links((before[name], after[name], y) for name, y in zip(order, ys)),
            points("ref, forget plot", ((bot[name], y) for name, y in zip(order, ys))),
            points("imi, forget plot", ((before[name], y) for name, y in zip(order, ys))),
            points("ppo, forget plot", ((after[name], y) for name, y in zip(order, ys))),
            *images,
        ],
    )


def play(games):
    names, ys, groups = development(games, CHECKPOINTS)
    width, height = 0.95, tall(ys, 0.17)
    edges = lefts([width] * 4, 0.19)
    panels = []
    for index, (left, (title, xlabel, xlim, xticks, value)) in enumerate(zip(edges, (
        ("Move variety", "Effective attack types", (4.6, 9.4), (5, 7, 9), variety),
        ("Weapon pickups", "\\% of weapon visits", (36, 74), (40, 55, 70), pickups),
        ("Lives lost", "Per game", (0, 1.9), (0, 1), None),
        ("Knockouts", "Damage per life taken", (142, 188), (150, 165, 180),
         lambda rows: total(rows, "damage_dealt") / total(rows, "stocks_taken")),
    ))):
        options = [*row_options(names, ys, not index), f"title={{({'abcd'[index]}) {title}}}", f"xlabel={{{xlabel}}}",
                   *span("x", *xlim), *ticks("x", xticks)]
        if value:
            body = row_marks(names, ys, [value(group) for group in groups])
        else:
            options.append("xmajorgrids=false")
            body = ["\\addplot[draw=none, forget plot] coordinates {(0,1)};"]
            for y, group in zip(ys, groups):
                low, lost = mean(group, "self_destructs"), mean(group, "stocks_lost")
                body += [
                    f"\\path[seg, fill={color}] (axis cs:{num(start)},{num(y - 0.22)}) rectangle "
                    f"(axis cs:{num(stop)},{num(y + 0.22)});"
                    for start, stop, color in ((0, low, "lost3"), (low, lost, "lost1"))
                ]
        panels.append(axis(left, width, height, options, body))
    return "\n".join(panels)


def latency(games):
    played = [row for policy in (IMITATION, "ppo2048", "ppo4096") for row in games[BANK, policy]]
    edges = np.arange(0, 40.01, 0.5)
    shapes, peak = {}, 0
    for column in ("decision_p95_ms", "decision_median_ms"):
        values = [float(row[column]) for row in played]
        counts, _ = np.histogram(values, edges)
        if counts.sum() != len(values) or len(values) != 2100:
            raise ValueError(f"{column} has games beyond {edges[-1]} ms")
        shapes[column] = " ".join(f"({num(edge)},{count})" for edge, count in zip(edges, [*counts, 0]))
        peak = max(peak, counts.max())
    top = 100 * (peak // 100 + 1)
    return axis(
        0, 4.2, 1.0,
        ["xlabel={Milliseconds per decision}", "ylabel={Games}", *span("x", 0, 40),
         *ticks("x", range(0, 41, 8)), *span("y", 0, top), *ticks("y", range(0, top + 1, 200))],
        [
            f"\\addplot[const plot, fill=linkgray, draw=none] coordinates {{{shapes['decision_p95_ms']}}} \\closedcycle;",
            f"\\addplot[const plot, fill=ppoblue, draw=none] coordinates {{{shapes['decision_median_ms']}}} \\closedcycle;",
            f"\\addplot[const plot, black!55, line width=0.5pt] coordinates {{{shapes['decision_p95_ms']}}};",
            f"\\draw[black, line width=0.9pt] (axis cs:{TICK_MS},0) -- (axis cs:{TICK_MS},{top});",
            f"\\node[anchor=north west, font=\\footnotesize, inner sep=3pt] at (axis cs:{TICK_MS},{top}) {{one game tick}};",
            f"\\node[anchor=east, font=\\footnotesize, inner sep=3pt] at (axis cs:7.4,{num(0.8 * top)}) {{median}};",
            f"\\node[anchor=west, font=\\footnotesize, inner sep=3pt] at (axis cs:19.5,{num(0.2 * top)}) {{95th percentile}};",
        ],
    )


def loss():
    curves = {
        curve["width"]: curve["history"]
        for curve in json.loads((DATA_DIR / "imitation-loss.json").read_text())["curves"]
    }
    repeats = {round(point["baseline_repeat_accuracy"], 9) for history in curves.values() for point in history}
    if len(repeats) != 1:
        raise ValueError("The validation sample changed between evaluations")
    repeat = 100 * repeats.pop()
    lines = ((512, "black!45, line width=0.8pt, densely dotted"), (384, "black!60, line width=0.8pt, densely dashed"),
             (256, "ppoblue, line width=0.9pt"))
    height = 1.25
    a, b = lefts((1.9, 1.9), 0.75)
    seen = ["xlabel={Target decisions seen (billions)}", *span("x", 0, 1.2), *ticks("x", (0, 0.4, 0.8, 1.2))]

    def drawn(value):
        return [
            f"\\addplot[{style}, forget plot] coordinates {{"
            + " ".join(f"({num(point['targets_seen'] / 1e9, 4)},{num(value(point), 4)})" for point in curves[width])
            + "};"
            for width, style in lines
        ]

    where, images = key([(f"Width {width}" if width == 256 else str(width), style) for width, style in reversed(lines)],
                        (b + 1.9) / 2, a, 1.9, height)
    return "\n".join((
        axis(a, 1.9, height, ["curve", "title={(a) Held-out loss}", "ylabel={Nats per action}", *seen,
                              *span("y", 0.22, 0.34), *ticks("y", (0.22, 0.26, 0.30, 0.34), ("$0.22$", "$0.26$", "$0.30$", "$0.34$")),
                              *where],
             drawn(lambda point: point["loss"]) + images),
        axis(b, 1.9, height, ["curve", "title={(b) Held-out accuracy}", "ylabel={\\% of actions}", *seen,
                              *span("y", 84, 92), *ticks("y", (84, 86, 88, 90, 92))],
             [f"\\draw[black, line width=0.6pt] (axis cs:0,{num(repeat)}) -- (axis cs:1.2,{num(repeat)});",
              f"\\node[anchor=south east, font=\\footnotesize, inner sep=2pt] at (axis cs:1.2,{num(repeat)}) "
              "{repeat the last action};", *drawn(lambda point: 100 * point["accuracy"])]),
    ))


def coverage():
    review = json.loads((COVERAGE_DIR / "review.json").read_text())
    levels = {"Weak": "3", "Easy": "4", "Medium": "5", "Hard": "6", "Extreme": "7", "Chosen": "8"}
    if (review["reference_games"], review["expert_games"], review["overall"]["imitation_games"]) != (5440, 1724, 524):
        raise ValueError("The state-coverage review changed")
    names, ys = list(levels), list(range(len(levels), 0, -1))
    width, height = 1.85, tall(ys)
    a, b = lefts((width, width), 0.4)

    def value(name, who, measure):
        return 100 * review["by_difficulty"][levels[name]][who][measure][0]

    rare = [[value(name, who, "rare_fraction") for name in names] for who in ("imitation", "expert")]
    risk = [
        [value(name, "imitation", measure) for name in names]
        for measure in ("loss_within_2s_if_common", "loss_within_2s_if_rare")
    ]
    other = "only marks, mark=diamond, mark size=2.5pt, mark options={draw=black!70, line width=0.8pt}"
    uncommon = "only marks, mark=diamond*, mark size=2.5pt, mark options={draw=black!75, fill=black!75}"
    shared = [*span("x", -0.6, 16.6), *ticks("x", (0, 4, 8, 12, 16))]
    where, images = key((("Imitation", "imi"), ("Held-out Chosen games", "ref")), a + width / 2, a, width, height)
    there, shapes = key((("Other states", other), ("Rare states", uncommon)), b + width / 2, b, width, height)
    return "\n".join((
        axis(a, width, height, [*row_options(names, ys, True), "title={(a) Time in rare states}", "xlabel={\\% of active time}",
                                *shared, *where],
             [links(zip(rare[1], rare[0], ys)), points("ref, forget plot", zip(rare[1], ys)),
              points("imi, forget plot", zip(rare[0], ys)), *images]),
        axis(b, width, height, [*row_options(names, ys, False), "title={(b) Life lost within 2 s}",
                                "xlabel={\\% of imitation's samples}", *shared, *there],
             [links(zip(risk[0], risk[1], ys)), points(other + ", forget plot", zip(risk[0], ys)),
              points(uncommon + ", forget plot", zip(risk[1], ys)), *shapes]),
    ))


def coverage_ppo():
    review = json.loads((COVERAGE_DIR / "ppo4096-review.json").read_text())
    rows = [(LEVELS[k], review["by_difficulty"][k]) for k in LEVELS if k != "1"]
    rows.append(("Overall", review["overall"]))
    ys = [7.4, 6.4, 5.4, 4.4, 3.4, 2.4, 1]
    measures = (
        (r"(a) Active time\\in rare states", "rare_fraction", 16),
        (r"(b) Life lost within 2 s\\from rare states", "loss_within_2s_if_rare", 16),
        (r"(c) Life lost within 2 s\\from other states", "loss_within_2s_if_common", 4),
    )
    panels = []
    for i, (title, metric, limit) in enumerate(measures):
        def values(arm):
            return [100 * row[arm][metric][0] for _, row in rows]

        im, ppo, expert = values("imitation"), values("ppo4096"), values("expert")
        if max(im + ppo + expert) > limit:
            raise ValueError(f"Values out of range for {metric}")
        # Separate the two series vertically so both are visible even when the rates coincide.
        spans = " (nan,nan) ".join(
            f"({num(x)},{num(y+.16)})({num(z)},{num(y-.16)})"
            for x, z, y in zip(im, ppo, ys, strict=True)
        )
        panels.append(axis(
            i * 1.62, 1.34, tall(ys, .208),
            [*row_options([name for name, _ in rows], ys, i == 0), "title style={align=left}", f"title={{{title}}}",
             *span("x", -.055 * limit, 1.05 * limit), *ticks("x", [0, limit/2, limit],
             [r"$0\%$", fr"{limit//2}\%", fr"{limit}\%"])],
            [f"\\draw[black!25] (axis cs:0,1.7) -- (axis cs:{limit},1.7);",
             f"\\addplot[link, line width=1.5pt] coordinates {{{spans}}};",
             points("ref, forget plot", zip(expert, ys)),
             points("imi, forget plot", zip(im, [y + .16 for y in ys])),
             points("ppo, forget plot", zip(ppo, [y - .16 for y in ys]))],
        ))
    return "\n".join(panels)


def figures(games):
    yield "playing", None  # Hand-drawn TikZ source.
    tests = test_games(games)
    yield "ladder", ladder(games, tests)
    yield "progress", progress(games)
    yield "development-variants", policies(games, VARIANTS, (1.45, 1.1, 1.1), ((-90, 330), (0, 150, 300)), (
        "Weapon pickups", "\\% of weapon visits", (-6, 76), (0, 35, 70), pickups))
    yield "imitation-loss", loss()
    yield "state-coverage", coverage()
    yield "state-coverage-ppo", coverage_ppo()
    yield "scores-bots", scores_bots(games)
    yield "measures-bots", measures_bots(games)
    yield "scores-stages", scores_stages(games)
    yield "fresh-games", fresh(games)
    yield "training-games", training(games)
    yield "development-checkpoints", policies(games, CHECKPOINTS, (1.75, 1.1, 1.1), ((-60, 420), (0, 200, 400)), (
        "Game length", "Seconds", (70, 240), (100, 150, 200), lambda rows: mean(rows, "seconds")))
    yield "selfplay-test-games", selfplay(games, tests)
    yield "attack-mix", attack_mix(games)
    yield "play-checkpoints", play(games)
    yield "decision-time", latency(games)


def render_png(pdf_path: Path, png_path: Path, dpi: int = 240) -> None:
    import pymupdf

    doc = pymupdf.open(pdf_path)
    page = doc[0]
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    pix.save(png_path)
    doc.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("only", nargs="*", help="optional figure names to build")
    parser.add_argument("--png", action="store_true", help="also render each compiled PDF to figures/png/")
    parser.add_argument("--dpi", type=int, default=240, help="PNG render DPI (default: 240)")
    args = parser.parse_args()

    only = set(args.only)
    games = load_replay()
    source, build, out_pdf, out_png = HERE / "tex", HERE / "build", HERE / "pdf", HERE / "png"
    for folder in (source, build, out_pdf):
        folder.mkdir(exist_ok=True)
    if args.png:
        out_png.mkdir(exist_ok=True)
    for name in ("style.tex", "neurips_2026.sty"):
        shutil.copy(HERE / name, build / name)

    for name, drawing in figures(games):
        if only and name not in only:
            continue
        if drawing is None:
            picture = (source / f"{name}.tex").read_text()
        else:
            picture = "\\begin{tikzpicture}\n" + drawing + "\n\\end{tikzpicture}\n"
            (source / f"{name}.tex").write_text(picture)
        (build / f"{name}.tex").write_text(PREAMBLE + picture + "\\end{document}\n")
        done = subprocess.run(["tectonic", "-X", "compile", f"{name}.tex"], cwd=build, capture_output=True, text=True)
        if done.returncode:
            raise SystemExit(f"{name} did not compile:\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")
        pdf_path = out_pdf / f"{name}.pdf"
        shutil.copy(build / f"{name}.pdf", pdf_path)
        if args.png:
            render_png(pdf_path, out_png / f"{name}.png", dpi=args.dpi)
        print(f"wrote pdf/{name}.pdf" + (f" and png/{name}.png" if args.png else ""))


if __name__ == "__main__":
    main()
