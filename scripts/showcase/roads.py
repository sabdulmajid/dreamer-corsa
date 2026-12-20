"""Draw the four generated layouts from the game samples at the same scale."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mux import ROOT, check, digest, read

EVIDENCE = ROOT / "evidence/transfer"
ACCENTS = {"train": "#78d8ff", "test": "#d3f95b"}
TEXT, DIM, RULE = "#f3f7fb", "#acbccb", "#344351"


def courses(directories):
    plan = read(EVIDENCE / "plan.json")
    tracks = {}
    for folder in directories:
        manifest = read(folder / "manifest.json")
        path = folder / "track_data.json"
        check(digest(path) == manifest["files"][path.name], "Wrong game data")
        tracks[manifest["seed"]] = manifest, read(path)
    parents = set()
    for section in ("train", "test"):
        for spec in plan["training" if section == "train" else "test"]:
            manifest, data = tracks[spec["seed"]]
            check(manifest["split"] == section and all(manifest[k] == spec[k]
                  for k in ("seed", "mirror", "variant")), "Wrong track")
            check(manifest["parent_id"] not in parents, "Duplicate parent")
            parents.add(manifest["parent_id"])
            pts = np.array([[p["p"][0], p["p"][2]] for p in data["samples"]])
            yield spec["name"], section, data["metadata"]["lengthMeters"], \
                pts - (pts.min(0) + pts.max(0)) / 2


def chart(tracks):
    scale = 2
    out = Image.new("RGB", (1200 * scale, 376 * scale), "#0c131c")
    pen = ImageDraw.Draw(out)

    def label(x, y, text, size, color=TEXT, bold=False):
        try:
            font = ImageFont.truetype("Arial Bold.ttf" if bold else "Arial.ttf", scale * size)
        except OSError:
            font = ImageFont.load_default(size * scale)
        pen.text((x * scale, y * scale), text, anchor="mm", font=font, fill=color)

    def line(points, color, width=1):
        pen.line([tuple(round(v * scale) for v in p) for p in points], color,
                 width * scale, joint="curve")

    label(300, 37, "Training circuits", 24, ACCENTS["train"], True)
    label(900, 37, "Unseen circuits", 24, ACCENTS["test"], True)
    line([(600, 23), (600, 352)], RULE)
    line([(30, 69), (570, 69)], RULE)
    line([(630, 69), (1170, 69)], RULE)
    k = min(min(240 / np.ptp(p[:, 0]), 167 / np.ptp(p[:, 1])) for *_, p in tracks)
    for index, (name, section, length, p) in enumerate(tracks):
        center = 150 + index * 300
        pts = p * k + [center, 175]
        line([*pts, pts[0]], ACCENTS[section], 6)
        # At the timing line the car points along positive X on each road.
        x, y = pts[0]
        line([(x, y-10), (x, y+10)], TEXT, 4)
        line([(x+9, y-6), (x+16, y), (x+9, y+6)], TEXT, 3)
        label(center, 298, name, 24, bold=True)
        label(center, 334, f"{length/1000:.3f} km", 20, DIM)
    return out.resize((1200, 376), Image.Resampling.LANCZOS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tracks", type=Path, nargs=4)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    chart(list(courses(args.tracks))).save(args.output)
