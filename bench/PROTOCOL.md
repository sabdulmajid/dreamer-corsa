# Forecast protocol v1

**Task.** Predict how the LC26's speed and yaw rate change when one control changes. Yaw rate measures how quickly the car turns. [Run the benchmark](README.md) or [inspect the scored cases](sample/cases.json).

## What a model sees

Every 40 ms the game supplies one 64 × 64 RGB image, forward speed in m/s and right-positive yaw rate in rad/s. Each sensor reading after the first includes the command that led to it. The motion inputs use the game's float32 precision. Commands are normalized float32 pairs in [−1, 1].

For each proposal, the [evaluator](score.py) calls `reset(seed)`, feeds 32 readings in order and calls `predict` once. A context ending at index 92 contains readings 61 through 92 and commands 61 through 91. The proposed commands start at index 92. They generate readings 93 through 124. The model gets no future readings during prediction.

The supplied sequences include controls from a circuit-specific demonstration. They can give clues about upcoming bends. This test measures physical response given those commands. A [live driver](live/README.md) must choose its own commands.

## Where the 40 futures come from

We selected eight moments from the opening 28.96 seconds of Motion 04. They cover acceleration, high speed, braking and turns. The positions are fixed for development. Several contexts and forecasts overlap in time. Treat these as **eight selected moments on one training circuit**, not independent trials.

| Decision | Seconds from reset | Speed (km/h) | Turn rate (rad/s) | Steering shifts that left the track |
| ---: | ---: | ---: | ---: | ---: |
| 92 | 3.68 | 136.1 | +0.01 | 2 |
| 192 | 7.68 | 262.2 | −0.01 | 2 |
| 292 | 11.68 | 295.2 | −0.33 | 2 |
| 412 | 16.48 | 225.4 | +0.48 | 0 |
| 452 | 18.08 | 169.0 | +0.88 | 1 |
| 572 | 22.88 | 231.0 | −0.46 | 1 |
| 632 | 25.28 | 127.7 | −0.03 | 0 |
| 692 | 27.68 | 61.2 | −1.03 | 0 |

For each moment, the [physics runner](physics/README.md) rebuilds the car from reset five times. The first run uses the recorded controls. In the other four runs, it adds or subtracts 0.35 on the signed pedal or 0.10 on steering for eight decisions. It clips the commands, then resumes the 24 remaining recorded commands. No controller corrects the altered path.

The reference prefix and unchanged future must match the browser to within 0.00001 m/s and 0.00001 rad/s. The largest observed differences were below 0.00000000007 in both units. The alternate futures use the original LC26 physics in a separate process. The sample contains camera images only for the shared history.

## How to read the scores

1. **Unchanged forecast.** Compute the absolute difference between predicted and actual motion at each step of the reference sequence.
2. **Control effect.** For each alternative, subtract the unchanged prediction from the changed prediction. Do the same with the simulator readings. Take the absolute difference between these two effects. For example, if the simulator gives +5 km/h and the model gives −3 km/h, the error is 8 km/h.
3. **Coverage.** Exclude changes whose mean absolute shift over the first eight commands is below 0.10 for pedal or 0.05 for steering. The four excluded positive pedal shifts occur at decisions 92, 192, 292 and 572. Three are identical to the reference. One differs by less than 0.000001 per command.
4. **Failures.** Stop before the first interval with track departure, contact or invalid progress. Score both sequences through that last valid step. A failed first interval has no motion score. Keep failure counts and reasons. The eight departures all occurred in steering alternatives. The test does not score a model's ability to predict the departures themselves.
5. **Average.** Average over valid steps within each forecast, then weight the scored forecasts equally within each group. Speed errors use km/h and yaw errors use rad/s. The reference group covers 256 steps, the pedal group 384 and the steering group 453. These scores use different valid horizons. They cannot establish a lap time or a safe planner.

Both [baselines](baselines.py) use the most recent speed and yaw rate. Hold keeps them constant. Simple dynamics updates speed with a hand-set acceleration, a stronger braking term and a drag term proportional to speed squared. It moves yaw rate a quarter of the way toward a bounded steering target at each step. These constants describe a deliberately simple comparison model, not measured LC26 parameters.

## Inspect the throttle change

Run this example at the repository root. The stored branch name `brake` means a negative shift on the signed pedal. At decision 292, all eight original requests are full throttle. This change reduces throttle without applying the brakes.

```python
from bench.baselines import SimpleDynamics
from bench.dataset import load_cases
from bench.score import evaluate

cases = load_cases()
case = next(c for c in cases if c.origin == 292)
rows = evaluate(SimpleDynamics(), cases)["branches"]
base, lifted = [r for r in rows if r["origin"] == 292][:2]
for i in (7, 15, 31):
    actual = case.labels[1].speed_mps[i] - case.labels[0].speed_mps[i]
    predicted = lifted["predicted_speed_mps"][i] - base["predicted_speed_mps"][i]
    print(f"{(i+1)*0.04:.2f} s  simulated {actual*3.6:+.2f}  predicted {predicted*3.6:+.2f} km/h")
```

This example was chosen after inspecting the results. A speed advantage at one instant does not establish a faster trip through the corner. Compare position, route progress and exit time before drawing that conclusion.

We also ran this alternative in the original browser game. We sent the unchanged first 292 commands, then all 32 commands of the reduced-throttle branch. All 293 shared motion readings, including reset, matched exactly. The 32 subsequent browser readings agreed with the physics labels to within 0.000000000001 m/s and 0.000000000001 rad/s. The game reported no contact or departure in 12.96 seconds. This checks one alternative. The other changed sequences were evaluated in the physics runner.

## Rebuild the sample

The fixed [sample](sample/README.md) is the comparison input. Regeneration is an optional check of the collection process. Use a Unix shell with Bash and `realpath`, a clean recursive checkout, Node.js 24, Python 3.11 and Chrome with hardware WebGL. Use the same setup as the [live driver](live/README.md).

```sh
git submodule update --init --recursive
python3.11 scripts/driver/setup.py --venv .venv-driver
PYTHONPATH=python:. .venv-driver/bin/python -m bench.build --out runs/my-bench
python3.11 -m bench --sample runs/my-bench/sample
```

Use a fresh output directory. [The builder](build.py) fits the existing [Motion 04 recipe](../evidence/pace/best-fit.json) and checks its checkpoint against the [published audit](../evidence/pace/race04-audit.json). This fitting step uses a track-aware instructor. The [command generator](commands.ts) then uses the fitted controller with motion feedback. It reproduces the first 724 commands. The original game replays those commands with the teacher and autopilot disabled. The builder checks the command program, capture and physics replay before it writes a new sample.

The browser run uses RISE Short, LC26, a 5 m/s flying start, seed 0, the TV pod camera, 500 Hz physics and 25 Hz decisions. Every command lasts 20 ticks. The source run reached its 28.96 s limit with no contact or departure. The [game interface](../python/corsa_env/game.py) checks the rendering and control profile.

On the development Mac, the new fit matched the original checkpoint. Two browser captures produced identical commands and motion labels. Of 3,145,728 channel values in the selected contexts, 1,767 differed. The largest difference was 14 on a 0–255 scale. Use the bundled RGB bytes for model comparisons. The published hashes apply to those exact files. A different renderer may give different pixels. A changed fit or command hash stops the builder.

### Repeat the browser check

After the rebuild, run the following from the repository root. The last command prints the speed difference in km/h after 1.28 seconds. Expect approximately +5.31.

```sh
python3.11 - <<'PY'
from bench.dataset import load_cases
import json
from pathlib import Path

out = Path("runs/my-bench")
program = json.loads((out / "commands.json").read_bytes())
case = next(c for c in load_cases() if c.origin == 292)
program["commands"] = program["commands"][:292] + list(case.commands[1])
with (out / "lift.json").open("x") as stream:
    json.dump(program, stream)
PY
PYTHONPATH=python:. .venv-driver/bin/python -m bench.live \
  --commands runs/my-bench/lift.json --record runs/my-bench/lift
python3.11 - <<'PY'
import json
from pathlib import Path

root = Path("runs/my-bench")
base, lifted = [json.loads((root / d / "recording.json").read_bytes()) for d in ("capture", "lift")]
print(3.6 * (lifted["motion"][324][0] - base["motion"][324][0]))
PY
```

## Reporting a new result

Save `python3 -m bench --model my_model:MyModel --json` with your code revision, weight hashes, training data, any fitted readout, preprocessing, seed, device and runtime. State which inputs your model uses. Keep failures and all three score groups. The [public answers](sample/cases.json) make this useful for development. A generalization claim needs separate test circuits and a protocol fixed before model selection.
