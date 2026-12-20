"""Post-hoc comparison at three RISE markers before Sprint left the road."""
import argparse
import json
from pathlib import Path

from scripts.limit.corner import check_road, first
from scripts.pace.overlay import load_drive

ROOT = Path(__file__).resolve().parents[2]


def scan(episode, evidence):
    report = json.loads((ROOT / "evidence" / evidence / "audit.json").read_bytes())
    source, = report["episodes"]
    drive = load_drive(episode)
    if (drive.log_sha != source["files_sha256"]["states.json"]
            or drive.checkpoint != report["checkpoint_sha256"]
            or drive.video_sha != source["native_video_sha256"]):
        raise ValueError("Unverified input")
    records = json.loads((episode / "states.json").read_bytes())

    def sample(i):
        frame = drive.frames[i]
        return dict(video_seconds=i/25, distance_m=round(frame.distance, 2),
                    speed_kmh=round(frame.speed, 2), steer_pct=round(100*frame.steer, 1),
                    throttle_pct=round(100*frame.throttle, 1), brake_pct=round(100*frame.brake, 1))

    departure = next((sample(i) for i, r in enumerate(records) if r["info"]["off_track_time_s"]), None)
    return dict(states_sha256=drive.log_sha, checkpoint_sha256=drive.checkpoint,
                first_recorded_departure=departure,
                markers={str(s): sample(first(drive.frames, s)) for s in (4515, 4629, 4680)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("sprint", type=Path)
    args = parser.parse_args()
    check_road()
    result = dict(method="First 25 Hz sample at or past each marker. Last applied control. Positive steer is right.",
                  early_brake=scan(args.original, "limit/d"), sprint=scan(args.sprint, "speed/sprint"))
    print(json.dumps(result, indent=2, allow_nan=False))
