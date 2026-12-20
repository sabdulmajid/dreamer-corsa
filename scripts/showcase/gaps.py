"""Plot cumulative time differences at RISE turn markers for completed laps."""
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from mux import ROOT, check, read

STUDY = ROOT / "evidence/speed"
BASE = ROOT / "evidence/limit/d"
COLORS = {"Corner Exit": "#ffad67", "Sprint": "#77dbff", "Higher Target": "#d3f95b"}


def series():
    base = read(BASE / "splits.json")["markers"]
    for title in COLORS:
        study = STUDY / title.lower().replace(" ", "-")
        result = read(study / "compact.json")
        if not result["clean_lap"]:
            continue
        session = read(study / "splits.json")
        check(session["checkpoint_sha256"] == result["checkpoint_sha256"] and
              session["lap_ms"] == result["native_ms"], "Different run")
        out = []
        for a, b in zip(base, session["markers"], strict=True):
            check(a["marker"] == b["marker"], "Different turn labels")
            out.append((a["marker"], (b["elapsed_ms"] - a["elapsed_ms"]) / 1000))
        yield title, out


def draw(runs, path):
    canvas = Image.new("RGB", (2400, 1040), "#0c131c")
    d = ImageDraw.Draw(canvas)
    ink, muted = "#edf3f7", "#acbccb"

    def label(x, y, message, size=18, color=ink, anchor="lm", bold=False):
        try:
            font = ImageFont.truetype("Arial Bold.ttf" if bold else "Arial.ttf", 2*size)
        except OSError:
            font = ImageFont.load_default(2*size)
        d.text((2*x, 2*y), message, font=font, fill=color, anchor=anchor)

    label(40, 37, "Time difference from Early Brake", 26, bold=True)
    label(1160, 37, "RISE Short   /   Clean laps", 21, muted, "rm")
    values = [v for run in runs.values() for _, v in run]
    step = next(s for s in (.1, .2, .25, .5, 1, 2, 5, 10) if s*5 >= max(values)-min(values))
    low = min(-1, math.floor(min(values) / step))
    high = max(1, math.ceil(max(values) / step))
    x = lambda i: 220+123*i
    y = lambda v: 300+510*(high-v/step)/(high-low)
    for i in range(low, high+1):
        h = y(i*step)
        d.line([x(0), h, x(15), h], "#acbccb" if i == 0 else "#33414f", 3 if i == 0 else 2)
        label(93, h/2, f"{i*step:+.2f}" if i else "0", color=muted, anchor="rm")
    for j, (name, points) in enumerate(runs.items()):
        color = COLORS[name]
        c = 44+383*j
        d.line([2*c, 182, 2*c+46, 182], color, 9)
        label(c+34, 91, f"{name}   {points[-1][1]:+.3f} s", 21, color, bold=True)
        d.line([(x(i), y(v)) for i, (_, v) in enumerate(points)], color, 6, joint="curve")
        for i, (turn, t) in enumerate(points):
            d.ellipse([x(i)-8, y(t)-8, x(i)+8, y(t)+8], color)
            if not j:
                label(x(i)/2, 435, turn, 17, muted, "mm")
    label(40, 485, "Cumulative seconds at each marker. Below zero means ahead. Above zero means behind.",
          20, muted)
    canvas.resize((1200, 520), Image.Resampling.LANCZOS).save(path)


if __name__ == "__main__":
    draw(dict(series()), STUDY / "gaps.png")
