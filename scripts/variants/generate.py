"""Create a seeded LibreCorsa circuit and its colliders outside the pinned game."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.tracks.generate import VENDOR, sha, write_xml

PIN = "910669354127b71c3905c8cae0d31aefb695532a"


def signature(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def family(seed):
    """All variants of a parent, including its mirror, share one split."""
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("Expected a nonnegative 31-bit seed")
    sides = (4, 5, 6, 4, 5, 6, 4, 5, 7, 8)[seed % 10]
    return sides, {7: "validation", 8: "test"}.get(sides, "train")


def chicane(length, rng):
    # A four-arc detour. Heading changes sum to zero. The second half
    # cancels the first half's lateral shift. Keep a straight in the middle.
    radius = rng.uniform(45, 90)
    angle = math.radians(rng.uniform(22, 40))
    plateau = rng.uniform(16, 30)
    spare = length - 4 * radius * math.sin(angle) - plateau
    if spare < 34:
        angle = math.asin((length - plateau - 34) / (4 * radius))
        spare = 34
    if angle < math.radians(10):
        raise ValueError("Straight too short for the selected chicane")
    a, b = rng.choice([("lft", "rgt"), ("rgt", "lft")])
    degrees = math.degrees(angle)
    before = rng.uniform(.35, .65) * spare
    return [("str", before), (a, radius, degrees), (b, radius, degrees),
            ("str", plateau), (b, radius, degrees), (a, radius, degrees),
            ("str", spare - before)]


def layout(seed, variant=0, mirror=False):
    n, split = family(seed)
    if type(variant) is not int or not 0 <= variant < 2**31:
        raise ValueError("Expected a nonnegative 31-bit variant")
    # Jitter vertices on a circle to keep the parent convex. At corner i,
    # trim both edges by r_i tan(turn_i / 2) for an exactly tangent arc.
    rng = random.Random(seed)
    radius = rng.uniform(365, 525)
    vertices = [cmath.rect(radius, math.tau*(i+rng.uniform(-.1,.1))/n) for i in range(n)]
    edges = [b-a for a,b in zip(vertices,vertices[1:]+vertices[:1])]
    turns = [cmath.phase(x/edges[i-1]) for i,x in enumerate(edges)]
    radii = [rng.uniform(48,104) for _ in edges]
    trims = [r * math.tan(turn/2) for r,turn in zip(radii,turns)]
    lengths = [abs(e)-trims[i]-trims[(i+1)%n] for i,e in enumerate(edges)]
    start = lengths.index(max(lengths))
    parent_id = signature([n, lengths, turns, radii])
    rng = random.Random(f"{parent_id}.{variant}")
    choices = [i for i,length in enumerate(lengths) if length >= 145 and i != start]
    if not choices:
        raise ValueError("No space for a chicane")
    detours = rng.sample(choices, rng.randint(1, min(3, len(choices))))
    # Split the longest straight across the timing line.
    segments = [("str", lengths[start]*.4)]
    for j in range(1,n+1):
        i = (start+j) % n
        segments.append(("lft", radii[i], math.degrees(turns[i])))
        if i == start:
            segments.append(("str", lengths[i]*.6))
        elif i in detours:
            segments.extend(chicane(lengths[i],rng))
        else:
            segments.append(("str", lengths[i]))
    if mirror:
        flip = {"lft":"rgt","rgt":"lft","str":"str"}
        segments = [(flip[side], *args) for side,*args in segments]
    return dict(family=f"arc{n}", seed=seed, variant=variant, mirror=mirror, split=split,
                parent_id=parent_id, width_m=12, segments=segments, chicanes=len(detours))


def bench(straight_m):
    """Separate top-speed fixture. Keep 350 m behind the line for a straight run-up."""
    if type(straight_m) is not int or not 1000 <= straight_m <= 8000:
        raise ValueError("Expected a straight of 1,000 to 8,000 m")
    half = [("lft", 125, 90), ("lft", 125, 90)]
    segments = [("str", straight_m), *half, ("str", straight_m+350), *half, ("str", 350)]
    return dict(family="bench", seed=0, variant=0, mirror=False, split="bench",
                straight_m=straight_m, parent_id=signature(segments), width_m=12, segments=segments)


def check(segments):
    """Sample every metre or less. Reject nonlocal sections closer than 26 m."""
    p, direction, length = 0j, 0.0, 0.0
    points = []
    for item in segments:
        kind, value = item[:2]
        if kind == "str":
            distance, angle = value, 0
        else:
            if kind not in ("lft", "rgt") or value < 40 or not 0 < item[2] < 180:
                raise ValueError("Invalid turn")
            angle = math.radians(item[2]) * (1 if kind=="lft" else -1)
            distance = value * abs(angle)
        if not math.isfinite(distance) or distance <= 0:
            raise ValueError("Invalid distance")
        steps = math.ceil(distance)
        for i in range(steps):
            points.append((p,length))
            rotation = cmath.rect(1, direction)
            delta = angle / steps
            # Integrate the constant-curvature centreline exactly.
            p += rotation * ((cmath.rect(1, delta)-1)/(1j*angle)*distance if angle else distance/steps)
            direction += delta
            length += distance / steps
    if abs(p) > .001 or abs(abs(direction)-math.tau) > 1e-8:
        raise ValueError("Unclosed position or heading")
    cells = {}
    for pos, station in points:
        x, z = math.floor(pos.real/26), math.floor(pos.imag/26)
        for i in range(x-1,x+2):
            for j in range(z-1,z+2):
                for other,s in cells.get((i,j),[]):
                    ds = station-s
                    if min(ds,length-ds) >= 35 and abs(other-pos) < 26:
                        raise ValueError("Road or barrier overlap")
        cells.setdefault((x,z),[]).append((pos,station))
    return dict(length_m=length, closure_m=abs(p), samples=len(points),
                left_arcs=sum(x[0]=="lft" for x in segments),
                right_arcs=sum(x[0]=="rgt" for x in segments))


def build(folder, spec):
    expected = bench(spec["straight_m"]) if spec["family"]=="bench" else layout(spec["seed"],spec["variant"],spec["mirror"])
    if spec != expected:
        raise ValueError("Unregistered geometry or split")
    stats = check(spec["segments"])
    revision = subprocess.check_output(["git","rev-parse","HEAD"],cwd=VENDOR,text=True).strip()
    if revision != PIN:
        raise ValueError("Unexpected game revision")
    track = "dc_arc_" + signature(spec)[:16]
    dest = folder.resolve()/track
    if dest.exists():
        raise FileExistsError(dest)
    folder.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.resolve()) as tmp:
        tmp = Path(tmp)
        # The upstream importer writes to its own public/ tree. Run a clean copy
        # of the pinned conversion tools in a temporary directory, never in vendor.
        tools = tmp/"scripts/tracks"
        tools.mkdir(parents=True)
        for name in subprocess.check_output(["git","ls-files","scripts/tracks/*.py"],cwd=VENDOR,text=True).splitlines():
            if Path(name).parent == Path("scripts/tracks"):
                (tmp/name).write_bytes(subprocess.check_output(["git","show",PIN+":"+name],cwd=VENDOR))
        src = tmp/"source"
        src.mkdir()
        write_xml(spec,src/"track.xml")
        (src/"layout.json").write_text(json.dumps(spec,indent=2)+"\n")
        settings = dict(name=f"Arc {spec['seed']} v{spec['variant']}", layout="Generated",
                        country="",city="",description="Generated, flat research circuit.",
                        baseAltitudeM=0,pitboxes=1,profileSmoothSamples=.6,crestMinRadiusM=40,
                        credit=dict(title="Original generated track",author="dreamer-corsa contributors",
                                    short="Generated geometry",license="CC0-1.0",
                                    licenseUrl="https://creativecommons.org/publicdomain/zero/1.0/"))
        (src/"settings.json").write_text(json.dumps(settings)+"\n")
        def run(script,*args):
            cmd = [sys.executable,"-P",tools/script,*args]
            out = subprocess.run(cmd,cwd=tmp,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            if out.returncode:
                raise RuntimeError(out.stdout[-2000:])
        run("extract_sd_track.py",src,"--out-glb","source.glb","--out-settings","import.json",
            "--geometry-json","geometry.json","--no-scenery")
        meta = json.loads((tmp/"geometry.json").read_bytes())
        if meta["closureM"] > .001 or meta["texturesMissing"] or abs(meta["lengthM"]-stats["length_m"])>.01:
            raise ValueError("Invalid conversion")
        run("build_blender_track.py",track,"--glb","source.glb","--settings",src/"settings.json",
            "--no-line-opt","--no-compress","--no-register")
        built = tmp/"public/tracks"/track
        raw = json.loads((built/"track_data.json").read_bytes())["metadata"]
        if abs(raw["lengthMeters"]-stats["length_m"]) > max(1,stats["length_m"]*.001):
            raise ValueError("Wrong imported length")
        src.rename(built/"source")
        files = {str(p.relative_to(built)):sha(p) for p in sorted(built.rglob("*")) if p.is_file()}
        report = dict(track_id=track, parent_id=spec["parent_id"], split=spec["split"],
                      specification_sha256=signature(spec), librecorsa_commit=revision,
                      generator_sha256=sha(Path(__file__)), xml_writer_sha256=sha(ROOT/"tools/tracks/generate.py"),
                      family=spec["family"],seed=spec["seed"],variant=spec["variant"],mirror=spec["mirror"],
                      geometry=stats, game_length_m=raw["lengthMeters"], files=files)
        (built/"manifest.json").write_text(json.dumps(report,indent=2)+"\n")
        built.rename(dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--seed",type=int)
    source.add_argument("--straight-m",type=int)
    parser.add_argument("--variant",type=int,default=0)
    parser.add_argument("--mirror",action="store_true")
    args = parser.parse_args()
    if args.straight_m is not None and (args.variant or args.mirror):
        parser.error("No variants or mirrors for the speed fixture")
    spec = bench(args.straight_m) if args.straight_m is not None else layout(args.seed,args.variant,args.mirror)
    print(build(args.out,spec))
