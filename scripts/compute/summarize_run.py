"""Export measured pilot results without account paths or hardware identifiers."""
import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_directory
    result = {"kind": "compute_pilot", "driving_success_claim": False}
    for file, key in (("start-time.txt", "started_utc"), ("completed-time.txt", "completed_utc")):
        if (run / file).is_file():
            result[key] = (run / file).read_text().strip()
    if (run / "gpu.csv").is_file():
        rows = list(csv.DictReader((run / "gpu.csv").open()))
        result["gpus"] = [{key.strip(): value.strip() for key, value in row.items()
                           if key.strip() != "uuid"} for row in rows]
    if (run / "gpu-samples.csv").is_file():
        rows = list(csv.DictReader((run / "gpu-samples.csv").open()))
        samples = [int(row[" memory.used [MiB]"].strip().split()[0]) for row in rows]
        if samples:
            result["sampled_peak_gpu_memory_mib"] = max(samples)
            result["gpu_memory_sampling_interval_seconds"] = 2
    if (run / "jax.json").is_file():
        result["jax"] = json.loads((run / "jax.json").read_text())
    if (run / "webgl.json").is_file():
        graphics = json.loads((run / "webgl.json").read_text())
        passed = next((item for item in graphics["attempts"] if item.get("hardware")), None)
        result["webgl"] = {"accepted": graphics["accepted"]}
        if passed:
            result["webgl"].update({key: passed[key] for key in
                ("args", "renderer", "vendor", "frames", "milliseconds", "webglVersion")})
    for directory in ("dreamer-smoke", "dreamer-sim-smoke"):
        summary = run / directory / "summary.json"
        if summary.is_file():
            data = json.loads(summary.read_text())
            result[directory] = {key: data[key] for key in
                ("steps", "updates", "new_updates", "wall_seconds", "environment_steps_per_second",
                 "backend", "model", "driving_success_claim") if key in data}
            result[directory]["last_metrics"] = data.get("last_metrics", {})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
