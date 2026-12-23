# Can Dreamer predict what a pedal change will do?

**Adding Dreamer's imagined state reduced speed error by 0.015 km/h (0.48%).** We measured how much a brief pedal change altered the car's speed. The improvement was small on all nine drives. These forecasts did not control the car.

For example, at 7.32 seconds in the [first drive](../limit/a/audit.json), we reduced the requested pedal by 0.35 for 0.32 seconds. After 1.28 seconds the simulated car was **5.51 km/h slower** than the unchanged car. The motion model with Dreamer predicted **3.93 km/h faster**. This first pair in [the report](results.json) shows why a lower average error alone cannot justify using a forecast to choose the next command.

## Results

The primary score is the mean absolute error in the predicted **change** in speed over 1.28 seconds. Smaller values indicate better predictions. We used 107 active pedal changes. The last column includes another 33 small changes.

| Predictor | Speed error (km/h) | Yaw-rate error (rad/s) | Speed error with all 140 changes (km/h) |
| --- | ---: | ---: | ---: |
| Motion only | 3.076 | 0.03195 | 2.427 |
| Motion + Dreamer | 3.061 | 0.03193 | 2.415 |
| Revised regression | **2.949** | 0.03483 | **2.326** |
| Dreamer decoder | 4.995 | 0.03455 | 3.868 |
| Zero change | 4.386 | **0.02549** | 3.400 |

The matched comparison favored adding Dreamer by 0.005–0.036 km/h per drive. Leaving out one drive at a time changed the average gain to 0.012–0.016 km/h. The drives share a circuit and some model components. This range describes sensitivity to the sample. It cannot establish a gain on another circuit.

The revised regression had the lowest average speed error. At the final step its speed error reached 4.112 km/h, above 3.745 for motion + Dreamer. Predicting zero change gave the lowest average yaw-rate error.

**Could the model at least tell faster from slower?** We counted correct signs when the simulator's speed difference was at least 1 km/h. We averaged each model's three predictions before checking direction. The motion-only baseline is deterministic.

| Time from change | Follow the pedal sign | Motion only | Motion + Dreamer | Revised regression | Dreamer decoder |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.32 s | 95/95 | 85/95 | 84/95 | 83/95 | 71/95 |
| 0.64 s | 99/99 | 75/99 | 75/99 | 76/99 | 67/99 |
| 1.28 s | 97/102 | 79/102 | 79/102 | 77/102 | 38/102 |

Simply predicting “more pedal means faster” won every direction check. This rule gives no estimate of how much speed will change. A useful next test would compare learned forecasts with a simple model that predicts the size of the change from pedal and speed alone.

## The experiment

We used nine existing RISE Short drives. Six finished the lap and three ended off track. We selected eight moments per drive, including moments from the failed drives. The [protocol](../../scripts/action9/protocol.json) fixed sampling, exclusions and scoring in [commit `3ccf5bc`](https://github.com/sabdulmajid/dreamer-corsa/commit/3ccf5bcaeab1d84a6c7a6efbfddaa80d6432f6da) before these measurements. We already knew the lap outcomes and some earlier forecast results. This is a development study on one familiar track.

1. Rebuild the car's state by replaying from reset in [LC26 physics](../../scripts/pace/physics.ts). Check speed and yaw rate against the recording through the chosen moment. Also check the full unchanged continuation. Reject differences over 0.00001 m/s or rad/s.
2. Replay 32 commands over 1.28 seconds. Repeat with +0.35 or −0.35 added to the first eight signed pedal commands. Zero means coast, positive means throttle and negative means brake. Each request stays in [−1, 1]. Both alternatives use the recorded steering and return to the recorded pedal sequence after step eight. The driver cannot correct the new path.
3. Give Dreamer 32 observations ending at the chosen moment. Each has a 64 × 64 RGB image, speed and yaw rate. Use the preceding commands to update its memory. Reset memory for each window. Forecast each proposed command sequence without future sensor readings. Pair the same three random seeds across all alternatives.
4. At each step, subtract the unchanged forecast from the changed forecast. Compare that difference with the same subtraction in the simulator. Average the absolute error over steps and draws, then over active changes within each drive. Give each drive equal weight.

An **active change** moves the requested pedal by at least 0.10 on average over the eight steps after clipping. A car already at full throttle cannot add more. The report also scores every change with a valid replay. If a branch fails, both sequences end before the first failed step. Yaw rate measures how quickly the car turns.

## Replay coverage

The nine source drives gave 72 decision points. Two unchanged replays crossed the fixed limit *before* the pedal changed. We rejected both alternatives at each point. Their entries stay in the archive with empty curves. No replacement moments were added. A rejection measures how closely we reconstructed the starting state. It does not count as an off-track event.

| Recording | Planned decision | First mismatch | Seconds from reset | Track position | Max speed error (m/s) | Max yaw error (rad/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Speed target ×1.04](../speed/higher-target/audit.json) | 2660 | 2649 | 105.96 | 4,984 m | 1.07336 × 10⁻⁵ | 5.72188 × 10⁻⁶ |
| [Speed target ×1.12](../speed8/rise112/audit.json) | 2622 | 2433 | 97.32 | 4,659 m | 1.03460 × 10⁻⁵ | 8.41945 × 10⁻⁶ |

The maxima cover the replay through the first threshold crossing. Track position comes from the private recording at that decision. We do not know what caused the drift. The two affected drives still contribute their earlier moments.

The 70 accepted starting points gave 140 valid alternatives. All finished the 32-step simulation. Of the 1,120 proposed pedal adjustments, 342 reached a limit and had to be clipped. This affected 56 alternatives. We kept 23 of these in the primary analysis because the average requested change still reached 0.10. The other 33 enter only the all-valid score.

## What we compared

The [two matched regressions](../../scripts/limit/motion.py) learned one-step changes in speed and yaw rate from the same 114 windows in [Motion 02–04](../pace/high-speed-data.json). Each feeds predicted motion into its next step. Both fits use a ridge penalty of 0.5. The augmented fit [multiplies the 512 Dreamer features by 0.005](../../scripts/limit/motion.py#L71-L79) before applying that penalty. This reduces their influence. The small gain applies to this specific fit. It does not measure all the information available in Dreamer. We reused [their weights](../limit/motion.json) and the [frozen Dreamer checkpoint](../distill/probe.json). We did no new training.

- **Motion only** uses the last two motion readings, the previous command and the next proposed command. These give 28 features.
- **Motion + Dreamer** adds 512 features from the deterministic part of Dreamer's imagined state at each step. This is the primary comparison.
- **Revised regression** also adds terms for throttle at different speeds and for rapid pedal changes. The [earlier study](../forecast8/response.json) fitted these weights on Motion 02–04. This comparison changes more than one component.
- **Dreamer decoder** reads speed and yaw rate directly from the imagined state.
- **Zero change** always predicts the two commands will have identical effects.

## Score your own speed forecasts

Start with a working baseline. From the repository root, run these commands with Python 3. They use only the public files.

```sh
python3 -B scripts/action9/score.py --template > predictions.json
python3 -B scripts/action9/score.py predictions.json
```

The template predicts zero change. It reproduces **4.38587959 km/h** on the 107 active changes and **3.40030208 km/h** on all 140 valid changes.

Replace only `speed_kmh` in each of the 140 entries. Supply a single list of 32 finite numbers per entry, one per 40 ms step. Use **changed speed minus unchanged speed** in km/h. For example, −2 means the changed car is 2 km/h slower. Preserve the drive name, decision index (`origin`), requested shift (`offset`) and eight actual changes to the requested pedal (`pedal_delta`). The scorer checks every key and rejects missing or duplicate entries.

Use the template to test a rule based on the pedal changes alone. It contains no camera frames or starting speed. The answers are public. Treat this as an open comparison.

## Check the evidence

Run these commands at the repository root. They need only Python's standard library.

```sh
python3 -B scripts/action9/verify.py
python3 -B -m unittest scripts.action9.test_score
```

[results.json](results.json) contains the scores, per-drive differences, coverage and all examples. Its `summary` scores the 107 active changes. The `including_small` field scores all 140 valid changes. The `steps` keys 8, 16 and 32 mean 0.32, 0.64 and 1.28 seconds after the decision. Each example reports the mean predicted **speed difference** across draws. The main error calculation scores each draw before averaging.

[pairs.json.gz](pairs.json.gz) contains the differences for every step. Each point is [speed difference in km/h, yaw-rate difference in rad/s]. The model curves have an extra dimension for draws. The deterministic motion baseline has one draw. Values are rounded to eight decimal places before scoring. The archive includes changes to the requested pedal after clipping, failure flags and source hashes. An example is active only when its replay passed checks and its pedal change met the threshold.

The verifier checks the frozen protocol and recording hashes against the public audits, checks all pairs and recomputes the report. Repeating the simulation and model inference requires the original private recordings and checkpoints. The public archive contains no camera frames or complete command sequences.

<details>
<summary>Repeat the measurements with the original files</summary>

Use the repository's Node and Python driver environments. Run from the root with the simulator revision in the protocol. Set `$EPISODES` to the path of a private JSON file mapping each drive key in the protocol to a folder with `states.json` and `trajectory.npz`. Use a new output folder. The model loader checks the trusted original checkpoint hash before loading it.

```sh
export TSX_TSCONFIG_PATH="$PWD/packages/sim-runner/tsconfig.json"
mkdir -p "$WORK/branches"
python3 - "$EPISODES" "$WORK/branches" <<'PY'
import json, pathlib, subprocess, sys
for name, folder in json.load(open(sys.argv[1])).items():
    path = pathlib.Path(folder) / "states.json"
    with (pathlib.Path(sys.argv[2]) / (name + ".json")).open("x") as out:
        subprocess.run(["node", "--import", "tsx", "scripts/action9/branch.ts",
                        name, str(path)], check=True, stdout=out)
PY
PYTHONPATH=python:. python -B -m scripts.action9.run \
  --episodes "$EPISODES" --branches "$WORK/branches" \
  --world "$WORLD" --motion "$MOTION" --head "$HEAD_NPZ" \
  --revised "$RESPONSE_NPY" --out "$WORK/measured"
python3 -B scripts/action9/verify.py --score "$WORK/measured/pairs.json.gz"
```

`WORLD` is the saved RISE motion model directory. `MOTION` contains the verified Motion manifest and training archives. `HEAD_NPZ` contains the paired regressions. `RESPONSE_NPY` is the revised regression. The measurement script verifies these inputs against the public records.

</details>
