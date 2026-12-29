# Teach the driving policy to recover

The [earlier camera study](../../evidence/line12/README.md) brought the car closer to the instructor’s line. The car still left the road on every matched attempt. Here we train the part of Dreamer that chooses steering and pedals. A faster split only counts as a faster lap if the car finishes cleanly.

## What reaches the driver?

Every 40 ms, the driver gets a 64 × 64 colour image, forward speed and turn rate. The frozen recurrent world model updates its memory using those observations and the last issued action. The policy also reads the road from the current image. It gets no position, timing, map, circuit name or teacher command.

The [camera selector](../guidance8/camera.py) measures the visible contrast between asphalt and grass. It keeps a running score so that a single unusual frame does not switch the estimator. When the road edges are clear, their positions supply the main bend and speed estimates. Otherwise the original camera network supplies them.

The [new camera](../line12/README.md) predicts bend, speed, distance from the line and points 8, 16 and 32 metres along it. On the road-edge branch we limit its corrections and give them 15% weight. Otherwise we use the 40% blend from the previous study. Eleven additional inputs describe the path, speed errors and rotation. Both branches share one [trained actor](policy.py). The driver can combine its commands with the original actor’s commands. Both read the same current memory. Only the command sent to the game enters the next memory update.

## What the optimizer changed

The [feature builder](features.py) checks each recording against its manifest and matches the image crop to its training label. It runs the frozen Dreamer encoder and recurrent model from the start of each recording, with the actual preceding actions. We include 1,423 forward-facing launch examples that the camera fit omitted.

| Training source | Rows | Target |
|---|---:|---|
| Motion 02–04 on RISE Short and four road-edge drives on Arc Park and Switchback | 16,568 | Recorded steering and pedal at the measured motion |
| Sixteen earlier RISE drives, policy seeds 1–3 | 36,112 | Corrected command from the learner’s actual position, heading, speed and turn rate |

The [target builder](targets.py) uses circuit position only during data preparation. For a displaced car it estimates the direction to the instructor’s path. It limits the extra steering as speed increases, reduces speed demand when misaligned and limits throttle during excess rotation. These are approximate teaching commands. A controller did not drive 36,112 successful recoveries.

No earlier learner observation was more than 4 m/s above the instructor’s speed. In half of each batch, we vary speed by −6 to +10 m/s relative to the instructor and add turn-rate noise with a standard deviation of 0.29 rad/s. We recalculate the command targets. These are altered policy inputs with the original images and histories. They are not simulated vehicle transitions.

[Training](fit.py) starts from the original 1.12 driver. We update the mean-action network, its input projection and a new projection for the eleven path features. The two cameras and the world model stay frozen. We use supervised imitation learning with 3,600 batches of 256 examples, with extra weight on steering errors. The policy does not plan a route by searching imagined futures.

## How we test it

- [Recorded observations](probe.py) isolate how the actor reacts to altered speed and rotation on Motion 01. This lap was excluded from the new fits. It shows another drive on a familiar circuit.
- [Development runs](select.py) use seed 9 on RISE Short to choose a policy. The decision rule prefers a clean finish, then the shorter time. No clean finish means we compare distance before failure.
- [Full lap tests](run.py) use the same LC26, starting speed, approach and physics clock. The target is three clean times below 105,642 ms on seeds 11, 12 and 13. A new seed on the same road only tests repeatability.
- [Steering disturbance](recovery_test.py) tests one 160 ms steering error on a straight using seed 10. This cannot establish recovery from a spin.
- [Two new roads](roads.py) compare the selected driver with adaptive-fast. Both use the same image-based selector. We reserve both road families before selection and make no changes to the driver between circuits. The roads have new geometry but share a visual style.

The training scripts require original recording archives and a pinned feature file. We keep those large files outside Git. The released network and training scripts alone cannot recreate the training set.

## Run the selected policy

[See the scores and film](../../evidence/policy13/README.md). We selected **40% of the new steering and pedal commands plus 60% of the original commands**. This setting is separate from the visual estimates above. The recorded Motion 01 probe measures the new policy alone with the selector disabled.

Start at the repository root after [setup](../../README.md#run-the-driver). The download contains the new camera and policy. Setup supplies the original policy and world model. Use a new output directory for each run. These commands assume Python 3.11, Chrome and Node 24.

```sh
set -e
mkdir -p runs/weights
curl -fL https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.1.0-alpha.2/actor.npz -o runs/weights/recovery-v1.npz
echo '046fcf88b957cdadf6a3ed7c21505963d5e403093e7322804a6998f72d626de3  runs/weights/recovery-v1.npz' | shasum -a 256 -c -
export PYTHONPATH=python:.
for mode in drive verify; do
  if [ "$mode" = verify ]; then flag=--verify; else flag=; fi
  .venv-driver/bin/python -B -m scripts.policy13.run \
    --model runs/weights/recovery-v1.npz --mix 0.4 --seed 11 \
    --out runs/recovery-rise $flag
done
```

The first command in the loop drives the car. The second recomputes every command from recorded observations and writes `11-stock/verified.json`. Here `stock` means no additional control filter. Use `--smoke` in both calls with a separate output directory for a 100-command check. A different renderer can change the driving outcome. Keep the original result even if the car leaves the road.

## Training record

We ran the fit on WATcloud with JAX 0.4.33 and Optax 0.2.3. See the [optimizer log](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.1.0-alpha.2/fit.json). The training archive contains 23 recordings. The driver selected the camera network for every RISE recording and road edges for every generated road. The image style can therefore reveal which type of road the car is on.

The following commands describe the original training job for a local archive. `ARCHIVE` must contain the original manifests and recordings in the [feature builder’s directory structure](features.py). Set `LINE` to the [camera weights](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.1.0-alpha.1/line.npz). Feature extraction checks the input files. Fitting checks the exact feature archive hash. Different numerical backends can produce different bytes.

```sh
export PYTHONPATH=python:.
.venv-driver/bin/python -B -m scripts.policy13.features --root "$ARCHIVE" \
  --weights runs/weights/lc26-rise-v1.npz --line "$LINE" --out features.npz
.venv-driver/bin/python -B -m scripts.policy13.fit --data features.npz \
  --weights runs/weights/lc26-rise-v1.npz --line "$LINE" --gpu --out fit
```

The fit pilot also requires the full feature archive. Add `--pilot` only to the fit command and use a separate output directory. The feature pilot checks extraction on a small sample.

## Rebuild and drive the reserved circuits

We tested generation with Python 3.13.7. Use the track environment only to build the roads. The drivers still use Python 3.11. Start from the root with the weights above. This takes six drives including two short checks. The procedure retains failed runs.

```sh
set -e
python3.13 -m venv .venv-tracks
.venv-tracks/bin/python -m pip install -r tools/tracks/requirements-lock.txt
.venv-tracks/bin/python -B -m scripts.policy13.prepare_roads --out runs/recovery-input
export PYTHONPATH=python:.
drive_road() {
  .venv-driver/bin/python -B -m scripts.policy13.roads \
    --input runs/recovery-input --out runs/recovery-transfer --seed "$seed" "$@"
}
for seed in 130261 130269 130279; do
  drive_road
  drive_road --verify
  drive_road --actor runs/weights/recovery-v1.npz --mix .4
  drive_road --actor runs/weights/recovery-v1.npz --mix .4 --verify
  if [ "$seed" != 130261 ]; then
    drive_road --actor runs/weights/recovery-v1.npz --mix .4 --compare
  fi
done
```

Seed 130261 tests the first 25 commands on a separate training layout. The two test comparisons write `results.json` under their seed directories. Local frames and times can differ from the published runs.
