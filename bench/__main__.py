"""Run a trusted forecasting adapter on fixed RISE Short camera contexts."""

import argparse
import json
from pathlib import Path

from .api import load_factory
from .dataset import SAMPLE, load_cases
from .score import evaluate

BASELINES = ("bench.baselines:Hold", "bench.baselines:SimpleDynamics")
RESULTS = Path(__file__).with_name("results.json")


def run(folder, specs, seed):
    cases = load_cases(folder)
    data = json.loads((folder / "hashes.json").read_bytes())
    return dict(protocol="corsa-forecast-v1", sample=data, seed=seed,
                models={spec: evaluate(load_factory(spec)(), cases, seed) for spec in specs})


def verify(report):
    expected = json.loads(RESULTS.read_bytes())
    actual = {**report, "models": {k: v["summary"] for k, v in report["models"].items()}}
    if actual != expected:
        raise ValueError("The input hashes or baseline scores differ from bench/results.json")


def display(report):
    print("Dreamer Corsa Bench · RISE Short · 32 steps at 25 Hz")
    for name, result in report["models"].items():
        print(f"\n{name}")
        print("Mean absolute error    speed (km/h)   yaw (rad/s)    scored    steps")
        for key, group in result["summary"].items():
            label = {"reference": "Unchanged forecast", "pedal": "Pedal effect",
                     "steering": "Steering effect"}[key]
            print(f"{label:<22}{group['speed_mae_kmh']:>11.4f}{group['yaw_mae_rad_s']:>14.5f}"
                  f"{group['scored']:>9}/{group['total']:<2}{group['scored_steps']:>7}")
            if group["inactive"]:
                print(f"  {group['inactive']} changes below threshold after clipping")
            for reason, count in group["failures"].items():
                print(f"  {count} {reason} events. Scored only the steps before failure.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", metavar="MODULE:FACTORY",
                        help="Trusted import with no required arguments. Default runs both baselines.")
    parser.add_argument("--seed", type=int, default=0, help="Reset seed shared by all forecasts")
    parser.add_argument("--sample", type=Path, default=SAMPLE, help="Directory containing a v1 sample")
    parser.add_argument("--json", action="store_true", help="Include the scores of all 40 branches")
    parser.add_argument("--verify", action="store_true", help="Require the published inputs and scores")
    args = parser.parse_args()
    if args.verify and (args.model or args.seed):
        parser.error("--verify needs both default models and seed 0")
    if not 0 <= args.seed < 2**31:
        parser.error("Use a nonnegative 31-bit seed")
    try:
        report = run(args.sample, (args.model,) if args.model else BASELINES, args.seed)
        if args.verify:
            verify(report)
        if args.json:
            print(json.dumps(report, indent=2, allow_nan=False))
        else:
            display(report)
            if args.verify:
                print("\nVerified the published sample and both baselines.")
    except (ValueError, TypeError, OSError, ImportError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
