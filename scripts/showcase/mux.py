"""Attach replay audio, check packet identity and probe each finished film."""

import argparse
import array
import hashlib
import json
import math
import subprocess
from pathlib import Path

NAMES = {
    "pace-d": "early-brake",
    "corner": "turn-seven",
    "futures-d": "forecast",
    "generated-d": "training-roads",
    "fastest": "balanced",
    "compare": "comparison",
    "generated-a": "balanced-training-roads",
    "generated": "original-training-roads",
    "futures": "balanced-forecast",
    "rise-a": "onboard-balanced",
    "rise-b": "onboard-late-brake",
    "rise-c": "onboard-attack",
    "rise-d": "onboard-early-brake",
    "arc0-reference": "arc-park-reference",
    "arc1-reference": "switchback-reference"
}
ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def stream_hash(path, stream):
    return subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", path, "-map", "0:" + stream,
        "-c", "copy", "-f", "hash", "-hash", "sha256", "-"
    ], text=True).strip().split("=")[1]


def inspect(path):
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-of", "json", path]))
    check(len(info["streams"]) == 2, "Expected one video and one audio stream")
    video, audio = info["streams"]
    check(video["codec_name"] == "h264" and audio["codec_name"] == "aac", "Codec mismatch")
    check(float(video["start_time"]) == float(audio["start_time"]) == 0, "Start offset")
    duration = float(video["duration"])
    check(abs(duration - float(audio["duration"])) < .002, "Duration mismatch")
    samples = array.array("f", subprocess.check_output([
        "ffmpeg", "-v", "error", "-xerror", "-i", path, "-map", "0:a",
        "-f", "f32le", "-ar", "12000", "-ac", "1", "-"]))
    rms = math.sqrt(sum(x * x for x in samples) / len(samples))
    check(.001 < rms < .7, "Invalid or silent audio")
    return dict(sha256=digest(path), bytes=path.stat().st_size,
                frames=int(video["nb_frames"]), duration_s=duration,
                audio_hz=int(audio["sample_rate"]), channels=audio["channels"],
                mono_rms_db=round(20 * math.log10(rms), 2))


def synchronized(report, *, approximate=False):
    speed, yaw = report["max_speed_error_mps"], report["max_yaw_error_rad_s"]
    if min(speed, yaw) < 0:
        return False
    if report.get("recorded_pose"):
        return (not report.get("approximate_audio") and not report["reference"]
                and report["frames"] >= 2 and report["corrections"] == report["frames"] - 2
                and 0 <= report["max_position_error_m"] < 1e-6
                and 0 <= report["max_quaternion_delta"] < 1e-6
                and speed < 1e-5 and yaw < 1e-5)
    if report.get("approximate_audio"):
        return (approximate and 0 <= report["first_drift_frame"] < report["frames"]
                and speed * 3.6 < .01 and math.degrees(yaw) < .01)
    return speed < 1e-5 and yaw < 1e-5


def mux(video, audio, output, original=None, *, approximate=False):
    report = read(audio.with_suffix(".json"))
    check(report["audio_sha256"] == digest(audio), "Unexpected audio")
    check(synchronized(report, approximate=approximate), "Audio replay diverged")
    check(report["video_sha256"] == digest(original or video), "Wrong source for audio")
    result = {"replay": report}
    if original and original != video:
        labels = read(video.with_suffix(".json"))
        check(labels["original_sha256"] == report["video_sha256"] and
              labels["output_sha256"] == digest(video) and
              labels["verification"]["checked_frames"] == labels["frames"], "Unverified edit")
        result["relabel"] = labels
    if not output.exists():
        subprocess.run(["ffmpeg", "-v", "error", "-n", "-i", video, "-i", audio,
                        "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", "-movflags",
                        "+faststart", "-map_metadata", "-1", output], check=True)
    for stream, src in [("v", video), ("a", audio)]:
        check(stream_hash(src, stream) == stream_hash(output, stream), "Stream changed")
    result.update(inspect(output))
    check(abs(report["duration_s"] - result["duration_s"]) < .002, "Incorrect audio window")
    if "relabel" in result:
        check(result["frames"] == result["relabel"]["frames"], "Frame count changed")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("originals", type=Path)
    parser.add_argument("edits", type=Path, help="Contains silent/ and audio/")
    parser.add_argument("output", type=Path)
    parser.add_argument("--only", choices=NAMES, nargs="+")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    prior = read(ROOT / "evidence/limit/videos.json")
    check(set(prior["files"]) == {name + ".mp4" for name in NAMES}, "Missing film")
    files = {}
    for name in args.only or NAMES:
        original = args.originals / (name + ".mp4")
        check(digest(original) == prior["files"][original.name]["sha256"], "Wrong original")
        video = args.edits / "silent" / original.name
        audio = args.edits / "audio" / (name + ".m4a")
        output = args.output / (NAMES[name] + ".mp4")
        result = mux(video if video.exists() else original, audio, output, original)
        files[output.name] = dict(original=original.name, **result)
        print(output.name, result["frames"], result["mono_rms_db"], flush=True)
    if not args.only:
        reel = args.output / "highlights.mp4"
        files[reel.name] = inspect(reel)
        manifest = dict(release="v0.6.0", base_url=prior["base_url"].replace("v0.5.0", "v0.6.0"),
                        files=files)
        (args.output / "videos.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
