"""Make a full RISE recording with validated controls and game replay audio.

Use a verified local evaluation folder and audio from audio.mjs, both from
the same episode. Pass a folder for the intermediate instrumented movie.
"""
import argparse
import json
from pathlib import Path

from scripts.pace.overlay import FPS, encode, load_drive, render, verify
from scripts.showcase.mux import ROOT, check, digest, mux, read


def build(run, audio, work, output):
    plan = read(ROOT / "evidence/speed/plan.json")
    episode = run / "train-evaluation/episode-000"
    drive = load_drive(episode)
    proof = read(run / "audit.json")
    (record,) = proof["episodes"]
    replay = read(run / "policy-replay-audit.json")
    learner = read(episode.parent / "evaluation.json")
    check(proof["trace_integrity_passed"] and replay["all_recorded_outputs_exact"] and
          proof["checkpoint_sha256"] == replay["checkpoint_sha256"] == drive.checkpoint and
          digest(episode.parent / "evaluation.json") == proof["evaluation_sha256"] and
          not learner["teacher_enabled"], "Driver identity check failed")
    check(drive.video_sha == record["native_video_sha256"] and
          drive.log_sha == record["files_sha256"]["states.json"] == read(
              audio.with_suffix(".json"))["source_sha256"], "Wrong recording")
    names = {profile: plan["names"][profile] for profile in plan["profiles"]}
    learners = read(ROOT / "evidence/speed/training.json")["learners"]
    followup = read(ROOT / "evidence/speed/calibration.json")
    names[followup["id"]] = followup["name"]
    learners[followup["id"]] = followup
    for receipt in (ROOT / "evidence/speed8").glob("rise*/checked.json"):
        setting = read(receipt)
        key = receipt.parent.name
        names[key] = f"RISE {setting['gain']:.2f}"
        learners[key] = setting
    (key,) = [k for k, item in learners.items() if item["checkpoint_sha256"] == drive.checkpoint]
    drive.title = names[key] + "  /  DreamerV3"
    work.mkdir(parents=True, exist_ok=True)
    name = names[key].lower().replace(" ", "-")
    silent = work / (name + ".mp4")
    count = len(drive.frames)
    check(count == record["native_video_frames_verified"] == record["actions"] + 1,
          "Missing source frames")
    check(not silent.exists() and not silent.with_suffix(".json").exists(), "Use fresh paths")
    encode(silent, render([drive], [0], count))
    result = dict(name=names[key], checkpoint_sha256=drive.checkpoint,
                  original_sha256=drive.video_sha, output_sha256=digest(silent),
                  frames=count, fps=FPS, audit_sha256=digest(run / "audit.json"),
                  verification=verify(silent, render([drive], [0], count), count))
    silent.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    return mux(silent, audio, output / silent.name, drive.video,
               approximate=name in ("sprint", "higher-target", "rise-1.08", "rise-1.12"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("run", "audio", "work", "output"):
        parser.add_argument(argument, type=Path)
    print(json.dumps(build(**vars(parser.parse_args())), indent=2, allow_nan=False))
