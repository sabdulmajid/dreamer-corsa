"""Compare the first 12 s of both frozen drives and both clean finishes.

PYTHONPATH=python:. python scripts/showcase/comparison.py /path/to/the/four/transfer/films
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import av
import numpy as np
from PIL import Image, ImageDraw

from scripts.pace.overlay import BLUE, LIME, MUTE, clock, text
from scripts.showcase.highlights import BLOCK, FPS, audio, luma, streams
from scripts.showcase.mux import ROOT, check, digest, inspect, read

W, H, BANNER = 800, 582, 138


def scenes(results):
    chapters, finishes = [], []
    for name in ("North Loop", "South Loop"):
        pair = {r["model"]: r for r in results if r["circuit"] == name}
        before, after = pair["Early Brake"], pair["Road Edges"]
        a, b = before["audit"], after["audit"]
        check(a["termination_reason"] == "collision" and b["native_valid_lap"] and
              a["track_sha256"] == b["track_sha256"], "Comparison needs the audited pair")
        left, right = before["filename"], after["filename"]
        count = 12 * FPS
        check(a["actions"] + 1 < count < b["actions"], "Wrong cut")
        chapters.append((name, f"Early Brake covered {a['on_road_timed_m']:.0f} m on track before a collision.",
                         "Same start   /   Left view holds after contact", count,
                         [(left, 0, a["actions"] + 1), (right, 0, count)]))
        end = b["actions"] + 1
        finishes.append((right, end - 6 * FPS, end))
    times = [clock(r["audit"]["native_lap_ms"]) for file, *_ in finishes
               for r in results if r["filename"] == file]
    chapters.append(("Road Edges", f"North Loop   {times[0]}       /       South Loop   {times[1]}",
                     "Last six seconds of each run", 6 * FPS, finishes))
    return chapters


def banner(scene, n):
    title, caption, note, *_ = scene
    image = Image.new("RGB", (2*W, BANNER), "#15202d")
    d = ImageDraw.Draw(image)
    text(d, 30, 43, title, 38, LIME if n == 2 else BLUE)
    text(d, 30, 96, caption, 27)
    text(d, 1570, 43, "LibreCorsa   /   LC26", 24, MUTE, "rm")
    text(d, 1570, 96, note, 23, MUTE, "rm", bold=False)
    return image


def encode(folder, chapters, tmp, out):
    args = ["ffmpeg", "-v", "error", "-nostdin", "-n"]
    graph, join = [], []
    for n, scene in enumerate(chapters):
        *_, length, clips = scene
        for i, (name, first, end) in enumerate(clips):
            args.extend(["-i", folder / name])
            pad = length - (end - first)
            graph.append(f"[{3*n+i}:v]trim=start_frame={first}:end_frame={end},"
                         f"setpts=PTS-STARTPTS,scale={W}:{H},setsar=1,"
                         f"tpad=stop={pad}:stop_mode=clone[c{n}{i}]")
        path = tmp / f"{n}.png"
        banner(scene, n).save(path)
        args.extend(["-loop", "1", "-framerate", str(FPS), "-i", path])
        _, first, end = clips[1]  # Audio follows the right view.
        graph.extend([
            f"[{3*n+2}:v]trim=end_frame={length},format=yuv420p[b{n}]",
            f"[c{n}0][c{n}1]hstack=shortest=1[views{n}]",
            f"[b{n}][views{n}]vstack=shortest=1[v{n}]",
            f"[{3*n+1}:a]atrim=start_sample={first*BLOCK}:end_sample={end*BLOCK},"
            f"asetpts=PTS-STARTPTS,afade=t=in:ns=480,afade=t=out:ss={length*BLOCK-480}:ns=480[a{n}]"
        ])
        join.append(f"[v{n}][a{n}]")
    graph.append("".join(join) + "concat=n=3:v=1:a=1[v][a]")
    subprocess.run(args + ["-filter_complex", ";".join(graph), "-map", "[v]", "-map", "[a]",
        "-c:v", "libx264", "-preset", "veryfast", "-threads", "4", "-crf", "20",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out],
        check=True)


def check_view(path, first, end, frames):
    worst = 0
    with av.open(str(path)) as source:
        stream, _ = streams(source)
        source.seek(int(Fraction(first, FPS) / stream.time_base), stream=stream)
        decoded = (f for f in source.decode(stream) if f.pts*f.time_base >= Fraction(first, FPS))
        for index, actual in enumerate(frames, first):
            if index < end:
                frame = next(decoded)
                check(frame.pts * frame.time_base == Fraction(index, FPS), "Source time")
                expected = luma(frame.reformat(width=W, height=H))[::3, ::3].astype(np.int16)
            worst = max(worst, float(np.abs(actual - expected).mean()))
    check(worst < 7, "Dropped or altered frames")
    return dict(file=path.name, sha256=digest(path), start=first, end_exclusive=end,
                hold_frames=len(frames)-(end-first), max_luma_mae=round(worst, 3))


def verify(folder, chapters, out):
    report = inspect(out)
    report.update(sound="Right view at normal speed", chapters=[])
    start, sound = 0, audio(out)
    with av.open(str(out)) as film:
        video, _ = streams(film)
        decoded = film.decode(video)
        for title, caption, note, count, clips in chapters:
            views = [[], []]
            for i in range(count):
                frame = next(decoded)
                check(frame.pts*frame.time_base == Fraction(start+i, FPS), "Output time")
                for side in range(2):
                    views[side].append(luma(frame)[BANNER::3, side*W:(side+1)*W:3].copy())
            sources = [check_view(folder / name, first, end, batch)
                       for (name, first, end), batch in zip(clips, views)]
            name, first, end = clips[1]
            a = audio(folder/name)[first*BLOCK+480:end*BLOCK-480].flatten().astype(float)
            b = sound[start*BLOCK+480:(start+count)*BLOCK-480].flatten().astype(float)
            similarity = float((a@b) / (np.linalg.norm(a) * np.linalg.norm(b)))
            check(similarity > .97, "Audio differs from the right view")
            report["chapters"].append(dict(title=title, caption=caption, note=note,
                start=start, frames=count, sources=sources, stereo_cosine=round(similarity, 5)))
            start += count
        check(start == video.frames and next(decoded, None) is None, "Wrong length")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    records = read(ROOT / "evidence/transfer/results.json")
    for record in records:
        check(record["video"]["sha256"] == digest(args.folder / record["filename"]), "Wrong film")
    cuts = scenes(records)
    output = args.folder / "new-roads.mp4"
    if not args.verify:
        with TemporaryDirectory() as folder:
            encode(args.folder, cuts, Path(folder), output)
    print(json.dumps(verify(args.folder, cuts, output), indent=2, allow_nan=False))
