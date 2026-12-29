# How the driver learned to correct its mistakes

A demonstration shows what to do when the car is already on the racing line. The hard case comes one decision later. If the learner turned too little, it now sees a different road from the one the instructor saw. Copying the instructor’s next command can leave it wide of the corner.

We trained the **policy**, the network that chooses steering, throttle and braking, on both situations. We kept DreamerV3’s world model and the two camera networks fixed. The [scored driver](../../evidence/policy13/README.md) combines this retrained policy with the original one.

[Run the selected policy](#run-the-selected-policy) · [Rebuild the test circuits](#rebuild-and-drive-the-reserved-circuits) · [Training commands](#training-record)

## What reaches the driver?

LibreCorsa sends one 64 × 64 colour image, forward speed and turn rate every 40 ms. Dreamer’s [world model](../../docs/MODEL.md) combines those readings with its previous memory and the last command the car actually received. The policies use that updated memory to choose the next command. The driver gets no map, track position, circuit name, clock or instructor command.

Two different calculations use a percentage. One changes the estimate of the road. The other changes the controls.

1. **Estimate the road.** The [image selector](../guidance8/camera.py) checks the contrast between asphalt and grass. When it can see both road edges clearly, they provide the main bend and speed estimates. Otherwise the original camera network supplies them. The [racing-line network](../line12/README.md) uses the same image to estimate the bend, speed, current offset and three points on the demonstrated path. Those points lie 8, 16 and 32 metres ahead.
2. **Use the new estimates.** On RISE, the retrained policy gives the racing-line estimates 40% weight. It [limits the old speed estimate](../line12/policy.py) to at most 4 m/s above the new one before mixing. When road edges guide the car, the path estimate supplies a [bounded correction](../line12/fusion.py) with 15% weight. Eleven additional values describe the path, speed errors and rotation.
3. **Combine commands.** Both policies use the same memory. At each step, the [selected driver](policy.py) takes **40% of the retrained policy’s command and 60% of the original policy’s command**. For example, if they request 50% and 100% throttle, the car gets 80%. Only the issued command enters the next memory update.

The weights in step 3 stay fixed on every circuit. This is a weighted average of two current decisions. The [earlier smoothing experiment](../../evidence/smooth11/README.md) averaged commands over time.

## Where the training targets came from

A target is the command we ask the policy to produce for one observation. The [feature builder](features.py) checks each recording, aligns the image with the command and rebuilds Dreamer’s memory from the start of the drive. It uses the commands that actually led to the recorded images, even when we replace a bad command as a training target.

| Source | Observations | How we set the target |
| --- | ---: | --- |
| Three laps from the [RISE motion controller](../../docs/RISE_PACE.md) and four drives following road edges on Arc Park and Switchback | 16,568 | Use the recorded steering and pedal commands at the recorded speed and turn rate. |
| Sixteen earlier attempts by the learner on RISE | 36,112 | Calculate a correction for the car’s actual position, heading, speed and turn rate. |
| **23 recordings** | **52,680** | Includes 1,423 examples from the approach to the start line. |

The [correction rules](targets.py) compare the learner’s position with the instructor’s path during data preparation. If the car points across the line, they reduce the requested speed. At high speed they limit how sharply the car steers back. They also limit throttle when the car rotates too quickly. These targets are estimates. The recordings do not contain 36,112 successful recoveries.

There were few examples of arriving too fast. Across the 36,112 learner observations, the car never exceeded the instructor’s speed by more than 4 m/s. For half of each training batch we varied speed from 6 m/s below to 10 m/s above the demonstrated speed, subject to limits. We also added noise to the turn rate with a standard deviation of 0.29 rad/s. We recalculated the target while keeping the image and history fixed. This taught responses to altered readings without simulating new vehicle motion.

## What the training changed

We started with the original RISE driver’s policy and its 1.12 camera calibration. The [training code](fit.py) updated the part of the policy that produces the mean command and the two transformations that combine its inputs. We ran 3,600 updates with 256 examples per update on a WATcloud RTX 2080 Ti. The training objective gave steering error five times the weight of pedal error.

This is **supervised imitation learning**. The training objective measures errors in the requested commands. The simulator measures lap time separately. Dreamer supplies memory during driving. The policy does not search through imagined laps.

### What the recorded images could tell us

We kept one more instructor lap, Motion 01, out of these fits. On 2,342 usable observations from that lap, we measured how far the commands differed from the instructor’s. We also [repeated the calculation](probe.py) after adding 8 m/s to the speed reading. The car did not move in response to those requests.

| Policy on the recording | Mean absolute steering error | Mean absolute pedal error | Brake requests with 8 m/s added |
| --- | ---: | ---: | ---: |
| Original RISE driver | 0.0802 | 0.5337 | 67.2% |
| Original policy with the racing-line camera | 0.0597 | 0.5473 | 76.0% |
| Retrained policy alone | 0.0384 | 0.2714 | 90.4% |

Steering and pedal commands range from −1 to +1. Negative pedal values request braking. We counted brake requests stronger than 5%. This test used the camera network throughout. The retrained policy alone came closest to the instructor, yet it left the road after 2,388 m in the [development drive](../../evidence/policy13/README.md#which-driver-did-we-race). That result led us to use the blend.

## Run the selected policy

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

The first pass through the loop drives the car. The second recomputes every command from recorded observations and writes `11-stock/verified.json`. Here `stock` means no additional control filter. Use `--smoke` in both calls with a separate output directory for a 100-command check. A different renderer can change the driving outcome. Keep the original result even if the car leaves the road.

## Training record

We ran the fit on WATcloud with JAX 0.4.33 and Optax 0.2.3. See the [optimizer log](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.1.0-alpha.2/fit.json). The training archive contains 23 recordings. The driver selected the camera network for every RISE recording and road edges for every generated road. The image style can therefore reveal which type of road the car is on.

**The original recordings stay outside Git.** The release is sufficient for driving and new evaluations. Repeating the training job requires the local archive. `ARCHIVE` must contain the original manifests and recordings in the [feature builder’s directory structure](features.py). Set `LINE` to the [camera weights](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.1.0-alpha.1/line.npz). Feature extraction checks the input files. Fitting checks the exact feature archive hash. Different numerical backends can produce different bytes.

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
