#!/usr/bin/env python3
"""Build original, closed analytic circuits through the pinned LibreCorsa converters."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "vendor/librecorsa"
GENERATOR_VERSION = 1


def num(parent, name, value, unit=None):
    attrs = {"name": name, "val": str(value)}
    if unit:
        attrs["unit"] = unit
    ET.SubElement(parent, "attnum", attrs)


def string(parent, name, value):
    ET.SubElement(parent, "attstr", {"name": name, "val": str(value)})


def section(parent, name):
    return ET.SubElement(parent, "section", {"name": name})


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(family: str, seed: int):
    rng = random.Random(seed)
    width = 12.0
    radius = round(rng.uniform(35, 50), 2)
    straight = round(rng.uniform(80, 140), 2)
    if family == "oval":
        segments = [("str", straight), ("lft", radius, 180), ("str", straight), ("lft", radius, 180)]
    elif family == "rounded_rectangle":
        side = round(rng.uniform(40, 90), 2)
        segments = [("str", straight), ("lft", radius, 90), ("str", side), ("lft", radius, 90)] * 2
    else:
        raise ValueError(f"Unknown family: {family}")
    return {"generator_version": GENERATOR_VERSION, "family": family, "seed": seed, "width_m": width,
            "segments": segments, "flat": True, "banking_deg": 0}


def write_xml(spec, path):
    root = ET.Element("params", {"name": "dreamer-corsa original circuit", "type": "param", "mode": "mw"})
    header = section(root, "Header")
    string(header, "name", f"Dreamer Corsa {spec['family']} {spec['seed']}")
    string(header, "category", "road")
    string(header, "author", "dreamer-corsa contributors")
    string(header, "description", "Original analytic circuit generated from declared parameters")
    num(header, "version", 4)
    surfaces = section(root, "Surfaces")
    for name, friction, color in [("asphalt", 1.0, (0.18, 0.19, 0.20)), ("grass", 0.4, (0.15, 0.4, 0.12)),
                                   ("barrier", 1.0, (0.75, 0.75, 0.75))]:
        s = section(surfaces, name)
        num(s, "friction", friction)
        for key, value in zip(("color R1", "color G1", "color B1"), color):
            num(s, key, value)
    main = section(root, "Main Track")
    num(main, "width", spec["width_m"], "m")
    num(main, "profil steps length", 2, "m")
    string(main, "surface", "asphalt")
    for side in ("Left", "Right"):
        s = section(main, f"{side} Side")
        num(s, "width", 5, "m")
        string(s, "surface", "grass")
        b = section(main, f"{side} Barrier")
        num(b, "width", 0.4, "m")
        num(b, "height", 1.0, "m")
        string(b, "style", "wall")
        string(b, "surface", "barrier")
    seq = section(main, "Track Segments")
    for i, item in enumerate(spec["segments"]):
        seg = section(seq, f"segment_{i:03d}")
        string(seg, "type", item[0])
        if item[0] == "str":
            num(seg, "lg", item[1], "m")
        else:
            num(seg, "radius", item[1], "m")
            num(seg, "arc", item[2], "deg")
        num(seg, "z start", 0, "m")
        num(seg, "z end", 0, "m")
        num(seg, "banking start", 0, "deg")
        num(seg, "banking end", 0, "deg")
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def run(command, log):
    with log.open("w") as out:
        result = subprocess.run(command, cwd=VENDOR, stdout=out, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Track command failed; see {log}\n{log.read_text()[-4000:]}")


def build(family, seed, track_id, split):
    if not track_id or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_" for c in track_id):
        raise ValueError("track_id must contain lowercase letters, digits, or underscores")
    spec = source(family, seed)
    source_hash = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    build_id = f"dc_{source_hash[:16]}"
    dest = ROOT / "assets/tracks" / track_id
    if (dest / "manifest.json").exists():
        old = json.loads((dest / "manifest.json").read_text())
        if old["source_hash"] != source_hash or old["split"] != split:
            raise ValueError(f"Refuse to change existing track identity {track_id}")
        if all(sha(dest / p) == h for p, h in old["files"].items()):
            print(f"Reuse {track_id}")
            return old
        raise ValueError(f"Existing track files changed: {track_id}")
    staging = ROOT / "work/track-build" / build_id
    src = staging / "source"
    src.mkdir(parents=True, exist_ok=True)
    write_xml(spec, src / "track.xml")
    (src / "layout.json").write_text(json.dumps(spec, indent=2) + "\n")
    settings = {
        "name": f"Dreamer Corsa {family} {seed}", "layout": "Original", "country": "", "city": "",
        "description": "Original generated research circuit. No imported track or scenery assets.",
        "baseAltitudeM": 0, "pitboxes": 1, "profileSmoothSamples": 0.6, "crestMinRadiusM": 40,
        "credit": {"title": f"Original generated {family}", "author": "dreamer-corsa contributors",
                   "url": None, "short": "Original procedural geometry", "license": "CC0-1.0",
                   "licenseUrl": "https://creativecommons.org/publicdomain/zero/1.0/"},
    }
    (src / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    run([sys.executable, "-P", "scripts/tracks/extract_sd_track.py", str(src), "--out-glb", str(staging / "source.glb"),
         "--out-settings", str(staging / "import-settings.json"), "--geometry-json", str(staging / "geometry.json"),
         "--no-scenery"], staging / "extract.log")
    geometry = json.loads((staging / "geometry.json").read_text())
    if geometry["closureM"] > 0.001 or geometry["texturesMissing"]:
        raise ValueError("Generated geometry is not closed or references missing textures")
    # A unique content ID prevents the upstream no-line-opt mode retaining an unrelated previous racing line.
    built = VENDOR / "public/tracks" / build_id
    if built.exists():
        shutil.rmtree(built)
    run([sys.executable, "-P", "scripts/tracks/build_blender_track.py", build_id, "--glb", str(staging / "source.glb"),
         "--settings", str(src / "settings.json"), "--no-line-opt", "--no-compress", "--no-register"], staging / "convert.log")
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dest / "source", dirs_exist_ok=True)
    shutil.copyfile(built / f"{build_id}.glb", dest / "track.glb")
    data = json.loads((built / "track_data.json").read_text())
    data["metadata"]["id"] = track_id
    data["metadata"]["mesh"]["url"] = f"/assets/tracks/{track_id}/track.glb"
    (dest / "track_data.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
    (dest / "LICENSE").write_text("Original generated geometry and layout source: CC0-1.0\nhttps://creativecommons.org/publicdomain/zero/1.0/\nConverter code retains its upstream licenses; see vendor/librecorsa.\n")
    validation = {"closure_m": geometry["closureM"], "length_m": geometry["lengthM"], "external_textures": [],
                  "analytic_nonintersecting_family": family, "physics_validation": "pending"}
    (dest / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    manifest = {"format": 1, "track_id": track_id, "family": family, "parent_id": source_hash,
                "seed": seed, "split": split, "generator_version": GENERATOR_VERSION, "source_hash": source_hash,
                "librecorsa_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=VENDOR, text=True).strip(),
                "python": sys.version.split()[0], "length_m": data["metadata"]["lengthMeters"],
                "asset_license": "CC0-1.0", "files": {p: sha(dest / p) for p in ["track.glb", "track_data.json", "source/track.xml", "source/layout.json", "source/settings.json"]}}
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Built {track_id}: {manifest['length_m']:.1f} m ({split})")
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=["oval", "rounded_rectangle"], default="oval")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--id", default="oval_train_001")
    p.add_argument("--split", choices=["train", "validation", "test"], default="train")
    args = p.parse_args()
    build(args.family, args.seed, args.id, args.split)
