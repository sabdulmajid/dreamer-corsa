"""Verify the v0.7 release using standard Python, with optional downloaded MP4s."""
import argparse
import json
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.limit.verify import attempt
from scripts.showcase.mux import ROOT, check, digest, read, synchronized
from scripts.transfer6.results import verify as transfer

SPEED = ROOT / "evidence/speed"
ROADS = ROOT / "evidence/transfer"
BASE = "https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/"


def check_training(plan, training):
    original = read(ROOT / "evidence/limit/d-training.json")
    check(training["plan_sha256"] == digest(SPEED / "plan.json"), "Wrong plan")
    check(training["frozen_digest"] == original["frozen_digest"] and
          training["adapted_world_sha256"] == plan["world_checkpoint_sha256"] ==
          original["adapted_world_sha256"], "Starting world changed")
    for path, sha in plan["training_files_sha256"].items():
        check(digest(ROOT / path) == sha, f"Training code changed in {path}")
    learners = training["learners"]
    check(set(learners) == set(plan["profiles"]) == set(plan["names"]), "Missing actor")
    for key, item in learners.items():
        check(item["settings"] == plan["profiles"][key] and
              item["reference_and_teacher_examples"] == 51641 and
              item["direct_teacher_examples"] == 7439, "Wrong training set")
        if key in plan["reuse_camera_sha256"]:
            check(item["camera_sha256"] == plan["reuse_camera_sha256"][key] ==
                  original["learners"]["d"]["camera_sha256"], "Camera changed")


def road_films():
    runs = read(ROADS / "results.json")
    transfer(runs)
    films = {r["filename"]: r["video"] for r in runs}
    short = read(ROADS / "comparison.json")
    end = 0
    for chapter in short["chapters"]:
        check(chapter["start"] == end and chapter["stereo_cosine"] > .97, "Cut or sound drift")
        end += chapter["frames"]
        for source in chapter["sources"]:
            film = films[source["file"]]
            check(film["sha256"] == source["sha256"] and
                  0 <= source["start"] < source["end_exclusive"] <= film["frames"] and
                  source["end_exclusive"] - source["start"] + source["hold_frames"] ==
                  chapter["frames"], "Comparison source")
    check(end == short["frames"] == 750, "Missing comparison frames")
    return {**films, "new-roads.mp4": short}


def verify(manifest, directory=None):
    plan, training = read(SPEED / "plan.json"), read(SPEED / "training.json")
    check_training(plan, training)
    extra = read(SPEED / "calibration.json")
    before = read(ROOT / "evidence/limit/d-training.json")
    check(extra["source_checkpoint"] == before["learners"]["d"]["checkpoint_sha256"] and
          extra["frozen_digest"] == before["frozen_digest"] and
          extra["evaluation_plan_sha256"] == digest(SPEED / "plan.json") and
          extra["script_sha256"] == digest(ROOT / "scripts/limit/calibrate.py") and
          extra["additional_updates"] == 0 and extra["gain"] == 1.04 and
          extra["settings"] == before["learners"]["d"]["settings"], "Wrong calibration")
    plan["names"][extra["id"]] = extra["name"]
    plan["profiles"][extra["id"]] = extra["settings"]
    training["learners"][extra["id"]] = extra
    expected = road_films()
    times = {}
    for key, name in plan["names"].items():
        stem = name.lower().replace(" ", "-")
        folder = SPEED / stem
        learner = training["learners"][key]
        times[name] = attempt(key, learner, plan, {}, folder)
        episode, = read(folder / "audit.json")["episodes"]
        film = read(folder / "film.json")
        view, sound = film["relabel"], film["replay"]
        check(view["name"] == name and view["checkpoint_sha256"] == learner["checkpoint_sha256"]
              and view["audit_sha256"] == digest(folder / "audit.json")
              and episode["native_video_sha256"] == view["original_sha256"] == sound["video_sha256"]
              and episode["files_sha256"]["states.json"] == sound["source_sha256"]
              and synchronized(sound, approximate=stem in ("sprint", "higher-target"))
              and episode["actions"] + 1 == view["verification"]["checked_frames"] ==
              film["frames"] == sound["frames"]
              and abs(film["duration_s"] - film["frames"]/25) < .002, name)
        expected[stem + ".mp4"] = film
    check(manifest["base_url"] == BASE and manifest["release"] == "v0.7.0" and
          set(expected) == set(manifest["files"]), "Film list")
    links = (SPEED / "README.md").read_text() + (ROADS / "README.md").read_text()
    for name, film in expected.items():
        check(BASE + name in links and film["channels"] == 2 and film["audio_hz"] == 48000 and
              -60 < film["mono_rms_db"] < 0, name)
        check(manifest["files"][name] == {k: film[k] for k in ("sha256", "bytes")}, name)
        if directory:
            file = directory / name
            check(file.stat().st_size == film["bytes"] and digest(file) == film["sha256"], name)
    return times


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path)
    args = parser.parse_args()
    print("Verified two new circuits, eight films and RISE lap times (ms, null for a failure)",
          json.dumps(verify(read(SPEED / "videos.json"), args.directory)))
