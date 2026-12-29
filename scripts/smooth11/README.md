# Test smoother LC26 controls with frozen weights

Use this experiment to check whether fewer small corrections help the [camera driver](../../docs/MODEL.md) finish a lap. A fast reference lap is useful for comparing speeds. It cannot supply the original camera observations or the driver's raw joystick commands.

## Run a matched comparison

Complete [local setup](../driver/README.md) first. Run these commands in the repository root. Choose a new output directory for each experiment. Each trial starts a new headless game. The experiment keeps camera frames and telemetry for verification.

```sh
export PYTHONPATH=python:.
python_driver=.venv-driver/bin/python
weights=runs/weights/lc26-rise-v1.npz
out=runs/control-comparison
"$python_driver" -B -m unittest scripts.smooth11.test_controls
for arm in stock filtered exit pace
do
  "$python_driver" -B -m scripts.smooth11.drive --seed 1 --arm "$arm" --weights "$weights" --out "$out" || exit 1
done
"$python_driver" -B -m scripts.smooth11.check --replay --output "$out/verified.json" "$out"/1-*
"$python_driver" -B -m scripts.smooth11.score --arms stock filtered exit pace \
  --data "$out/verified.json" "$out" --output "$out/summary.json"
```

Run the verification on the same processor architecture and software environment. It checks the applied physics steps, native timing, file hashes, camera format, and each proposed and issued command. The simulator can produce different camera images on different graphics hardware. A saved run can also give different floating-point results when its policy runs on a different processor.

| Command option | Behavior |
|---|---|
| `stock` | Run the published 1.12 speed calibration. |
| `filtered` | Smooth small steering and pedal changes. Pass stronger braking requests through immediately. |
| `exit` | Add throttle to positive requests. Increase it more when the steering and turn rate are small. |
| `pace` | Apply the stronger throttle increase under the same conditions. |

[The filter](control.py) sees the requested controls, previous issued controls, speed and turn rate. The [driver](drive.py) sends the issued command back into Dreamer's recurrent state. Only the evaluation code sees track position and the lap clock. There is no replay input to the driver. No training runs here.

Compare finish counts first. For each pair that finished, report the time difference and the change in smoothness. Smoothness here measures how much steering and signed pedal position change over 100 ms. The pedal signal equals throttle minus brake. Each calculation uses the absolute change between applied controls 50 physics ticks apart and averages over the timed lap. Lower values indicate less control movement. They do not measure passenger comfort.

The scorer pairs trials by renderer and inference seed. Use one platform per input folder. Give each run the same initial conditions and a single attempt. A positive time saving or percentage reduction favors the candidate. Set `--section-m 3000` to compare the first 3 km if every car drove that far without a fault. This additional diagnostic includes cars that later failed. It cannot replace the full lap result.

## Separate checks

- [Speed estimates](target.py) smooth the speed estimate before the actor sees it. The three options use no extra demand, a modest increase or a larger increase at high estimated speed. [Fixed gains](gain.py) use a separate calibration with no smoothing of the camera estimate. Both experiments retain the output filter. Each module accepts `--verify` for a separate command replay.
- [Transfer](transfer.py) tests a generated layout reserved for evaluation. It accepts the RISE camera or the existing `adaptive-fast` camera selector. The latter can choose road edges for the whole drive. [Verify transfer](verify_transfer.py) checks trace integrity, command filtering and physics. The transfer harness does not save images for policy replay.
- [Speed labels](labels.py) reproduce the training targets from Motion 02–04. The script then uses a specific leaderboard recording as a fourth speed profile or the only speed profile. It checks the pinned inputs and produces aggregate statistics and turn speeds. It makes no policy updates. This diagnostic needs the original local Motion archives, drive logs and matching leaderboard replay.

Keep logs, recordings, model weights and generated tracks outside Git. The public demo and release weights remain unchanged.
