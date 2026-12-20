# Road Edges

Can a camera trained on two simple roads help a DreamerV3 driver finish two new circuits? The [study plan](../../evidence/transfer/plan.json) specifies both test layouts, both drivers and the scoring rules.

**Early Brake** uses the original RISE camera estimator. **Road Edges** replaces that estimator. The DreamerV3 world model still updates its recurrent state from the full 64 × 64 image and motion. The same learned projection and mean actor use that state and the two camera estimates to choose steering and pedal. We change the visual inputs to the actor. We do not retrain its weights.

## What the camera learns

1. Each reference run supplies images, speed and yaw rate at 25 Hz. During training, [replay](labels.ts) reconstructs the LC26 pose and checks every reference action and motion reading. The label is the signed curvature needed to aim at the road centre 18 m ahead. Positive curvature means a right turn. Only the label calculation can read the road geometry.
2. At three fixed image rows, [the estimator](camera.py) looks for grey asphalt between green shoulders. It measures the horizontal offset at each depth. [Ridge regression](fit.py) fits three coefficients to predict the curvature label from those offsets. A zero intercept gives the opposite sign for a reflected view. The fit favours moderate coefficients if the training examples contain little variation.
3. A fixed rule starts from the median reference speed plus 5 m/s. It subtracts 4 m/s for each 0.01 per metre of estimated curvature magnitude. The requested target stays between 21 and 32 m/s. The actor can exceed the target. This rule and the grass detector are hand-designed.
4. At evaluation the [sensor filter](../variants/development.py) supplies only pixels, speed, yaw rate, episode flags and zero reward. The browser rejects teacher mode. The audit checks that every recorded policy output matches a fresh replay. It also verifies native timing, track limits and wall contact.

Two circuits can test transfer within this generator. They share flat, 12 m wide roads, green shoulders and a camera angle. The comparison changes the visual estimator and the speed rule together. It cannot isolate their separate effects or prove that a recurrent world model is necessary.

## Refit from fresh training laps

Use the [game and track setup](../../docs/VARIANTS.md). The examples assume Node 24, the Python learning environment at `.venv`, the converter environment at `.venv-tracks`, hardware WebGL, Chrome and FFmpeg. Run from the repository root.

```sh
export PYTHONPATH=python:.
export TSX_TSCONFIG_PATH=packages/sim-runner/tsconfig.json
export CORSA_CHROME_PATH='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
base=runs/road-edges
mkdir -p "$base"
park=$(.venv-tracks/bin/python scripts/variants/generate.py --out "$base" --seed 0)
switch=$(.venv-tracks/bin/python scripts/variants/generate.py --out "$base" --seed 1 --mirror)
node scripts/variants/collect.mjs "$park" "$base/park" 5000
node scripts/variants/collect.mjs "$switch" "$base/switch" 5000
.venv/bin/python scripts/variants/archive.py "$park" "$base/park"
.venv/bin/python scripts/variants/archive.py "$switch" "$base/switch"
.venv/bin/python scripts/transfer6/fit.py "$base" "$base/park" "$base/switch" "$base/camera.json" --fresh
```

The fit checks the training split, track IDs and recorded observation alignment. A new capture may differ across graphics devices. Omit `--fresh` to require the two original archive hashes. The source recordings and fitted weights stay local. The camera fit requires no Dreamer checkpoint.

## Run the frozen comparison

Full evaluation requires the local Early Brake checkpoint identified in the plan. The public aggregate records contain hashes, not the checkpoint. Set `actor` to its learner directory. Use one fresh output directory per attempt.

```sh
.venv/bin/python scripts/transfer6/drive.py smoke "$actor" "$base/camera.json" "$base/freeze.json" \
  --track "$park" --driver calibrated --out "$base/smoke"
.venv/bin/python scripts/transfer6/drive.py freeze "$actor" "$base/camera.json" "$base/freeze.json"
north=$(.venv-tracks/bin/python scripts/variants/generate.py --out "$base" --seed 9)
south=$(.venv-tracks/bin/python scripts/variants/generate.py --out "$base" --seed 19 --mirror)
for track in "$north" "$south"; do
  for driver in d calibrated; do
    out="$base/$(basename "$track")-$driver"
    .venv/bin/python scripts/transfer6/drive.py test "$actor" "$base/camera.json" "$base/freeze.json" \
      --track "$track" --driver "$driver" --out "$out" || exit 1
    .venv/bin/python scripts/transfer6/drive.py test "$actor" "$base/camera.json" "$base/freeze.json" \
      --track "$track" --driver "$driver" --out "$out" --verify || exit 1
  done
done
```

The simulator records its original 1280 × 720 camera directly with WebCodecs at 25 Hz. To add telemetry and engine sound to a verified run, set `track` and `out` to that run's paths. The [audio renderer](../showcase/AUDIO.md) uses a separate replay of the recorded commands. Motion must match the original speed and yaw rate within 0.00001.

```sh
.venv/bin/python scripts/transfer6/video.py "$out" "$out/overlay.mp4"
node --import tsx scripts/showcase/audio.mjs --states "$out/states.jsonl" \
  --video "$out/native-canvas.mp4" --track "$track" --output "$out/engine.m4a"
.venv/bin/python scripts/transfer6/video.py "$out" "$out/overlay.mp4" \
  --audio "$out/engine.m4a" --output "$out/drive.mp4"
```
