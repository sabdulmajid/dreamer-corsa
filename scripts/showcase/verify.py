"""Check the release manifest and optionally all downloaded files. Python 3.11+."""

import argparse
from pathlib import Path

from mux import NAMES, ROOT, check, digest, read


def verify(directory=None):
    old = read(ROOT / "evidence/limit/videos.json")["files"]
    guide = ROOT / "evidence/showcase"
    new = read(guide / "videos.json")
    edit = read(guide / "highlights.json")
    files = new["files"]
    check(set(files) == {n + ".mp4" for n in [*NAMES.values(), "highlights"]}, "Wrong set")
    check(len(old) == len(NAMES), "Archive size changed")
    for src, dst in NAMES.items():
        item = files[dst + ".mp4"]
        replay = item["replay"]
        check(item["original"] == src + ".mp4" and
              old[item["original"]]["sha256"] == replay["video_sha256"], "Original mismatch")
        check(0 <= replay["max_speed_error_mps"] < 1e-5 and
              0 <= replay["max_yaw_error_rad_s"] < 1e-5, "Motion mismatch")
        length = 0
        for win in replay["windows"]:
            check(0 <= win["start"] < win["start"] + win["frames"] <= replay["frames"],
                  "Window out of bounds")
            length += win["frames"] / (25 * win.get("speed", 1))
        check(0 <= replay["silent_tail_s"] <= 2 and
              abs(length + replay["silent_tail_s"] - item["duration_s"]) < .001, "Audio drift")
        if "relabel" in item:
            labels = item["relabel"]
            check(labels["original_sha256"] == replay["video_sha256"] and
                  labels["verification"]["checked_frames"] == item["frames"], "Unverified labels")
    end = 0
    for cut in edit["cuts"]:
        src = files[cut["source"]]
        first, last = cut["film_frames"]
        check(src["sha256"] == cut["sha256"] and cut["source_frames"][1] <= src["frames"],
              "Wrong highlight source")
        check(first == end and last - first == cut["checked_frames"] and
              cut["stereo_cosine"] > .99, "Highlight coverage")
        end = last
    check(end == files[edit["file"]]["frames"] and
          files[edit["file"]]["sha256"] == edit["sha256"], "Wrong highlights")
    text = (guide / "README.md").read_text()
    for name, record in files.items():
        check(new["base_url"] + name in text, f"Missing guide link for {name}")
        check(record["channels"] == 2 and record["audio_hz"] == 48000 and
              -60 < record["mono_rms_db"] < 0, f"Audio settings for {name}")
        if directory:
            path = directory / name
            check(path.stat().st_size == record["bytes"] and digest(path) == record["sha256"],
                  f"Mismatch for {name}")
    print(f"{len(files)} films checked" + (" with local SHA-256 verification" if directory else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path)
    verify(parser.parse_args().directory)
