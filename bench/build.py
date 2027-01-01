"""Rebuild the public sample from the original game. Run from the repository root."""

import argparse
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

from .dataset import FRAME_BYTES, ORIGINS, STEPS, load_cases
from scripts.driver.setup import check_game


def run_ts(script, source):
    env = dict(os.environ, TSX_TSCONFIG_PATH=str(Path("packages/sim-runner/tsconfig.json").resolve()))
    return subprocess.check_output(["node_modules/.bin/node", "--import", "tsx",
                                    "bench/" + script, source], env=env)


def build(out):
    check_game()
    audit = json.loads(Path("evidence/pace/race04-audit.json").read_bytes())
    out.mkdir(parents=True, exist_ok=False)
    # Train the source controller with the existing public recipe, before capture.
    fit = out / "fit"
    subprocess.run(["bash", "scripts/pace/search.sh", "evidence/pace/best-fit.json", fit], check=True)
    model = fit / (audit["checkpoint_sha256"] + ".json")
    if sha256(model.read_bytes()).hexdigest() != audit["checkpoint_sha256"]:
        raise ValueError("Motion 04 checkpoint differs from the published fit")
    program = run_ts("commands.ts", model)
    if sha256(program).hexdigest() != "68e377334b2d51e11172f8c8c69417cf95c0eafcca18b91815a7486238616ea8":
        raise ValueError("Motion 04 prefix changed")
    commands = out / "commands.json"
    commands.write_bytes(program)
    capture = out / "capture"
    subprocess.run([sys.executable, "-m", "bench.live", "--commands", commands,
                    "--record", capture], check=True)
    pack(capture, out, audit, json.loads(program))


def pack(capture, out, audit, program):
    summary = json.loads((capture / "summary.json").read_bytes())
    log = json.loads((capture / "recording.json").read_bytes())
    if (summary["mode"] != "command_replay" or summary["teacher_enabled"] is not False
            or summary["game_commit"] != audit["simulator"] or summary["track_sha256"] != audit["track_sha256"]
            or summary["off_track_s"] or summary["contact_s"] or summary["termination"] != "time_limit"
            or log["commands"] != program["commands"] or log["seed"] != program["seed"]):
        raise ValueError("Unexpected browser replay or incomplete command program")
    recording = out / "recording.json"
    recording.write_text(json.dumps(dict(log, origins=ORIGINS), allow_nan=False) + "\n")
    results = json.loads(run_ts("physics/replay.ts", recording))
    rgb = (capture / "rgb.bin").read_bytes()
    if len(rgb) != len(log["motion"]) * FRAME_BYTES:
        raise ValueError("Missing or extra frames in the recording")
    frames = bytearray()
    for case in results["cases"]:
        end = case["origin"] + 1
        start = end - STEPS
        frames.extend(rgb[start * FRAME_BYTES:end * FRAME_BYTES])
        case["history"] = log["motion"][start:end]
        case["previous"] = log["commands"][start:end - 1]
        if case["branches"][0]["commands"] != log["commands"][end - 1:end - 1 + STEPS]:
            raise ValueError("Reference commands are misaligned")

    sample = out / "sample"
    sample.mkdir()
    dataset = dict(version=1, source_fit_sha256=audit["checkpoint_sha256"],
                   action_hz=25, physics_hz=500, vehicle="lc26", camera="tv_pod", **results)
    files = {"cases.json": (json.dumps(dataset, allow_nan=False, separators=(",", ":")) + "\n").encode(),
             "contexts.rgb.gz": gzip.compress(frames, mtime=0)}
    for name, data in files.items():
        (sample / name).write_bytes(data)
    hashes = {name: sha256(data).hexdigest() for name, data in files.items()}
    (sample / "hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    print(f"Validated {len(load_cases(sample))} contexts in {sample}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory under runs/")
    build(parser.parse_args().out)
