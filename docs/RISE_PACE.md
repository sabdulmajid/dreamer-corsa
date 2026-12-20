# Training for lap time in LibreCorsa

Use the [recordings and measured results](../evidence/pace/README.md) to compare two different kinds of driver on RISE Motordrome Short. For example, at the Link Hairpin the driver needs to slow down before the tight bend, reach the inside edge and accelerate without spinning. A high speed alone will not produce a fast lap.

## What each driver learns

| Question | Visual DreamerV3 | Motion spline |
| --- | --- | --- |
| Training signal | Seven camera demonstrations with new speed and steering targets | One clean fast demonstration per fitted policy |
| Live observations | 64 × 64 game camera, speed and yaw rate | Speed and yaw rate only |
| Computation | Trained camera network, recurrent Dreamer state and trained mean actor | Fitted curves for a specific run plus fixed feedback equations |
| What can go wrong? | The camera can miss a late braking point. High-speed images differ from training. | Errors in estimated distance and direction accumulate. A different start can invalidate the learned sequence. |
| What does it test? | How far a camera-assisted policy can improve by changing labels and training | How fast a repeatable start and detailed memory of this circuit can go |

The second model has no Dreamer weights. Both take actions in the original game. Both use the same LC26, T-cam, 5 m/s reset, automatic gear changes and clutch, semi-pro aids, 35 kg initial fuel and soft tyres. The original game runs 20 physics ticks of 2 ms per decision. It holds the steering and signed pedal commands for 40 ms. This interface does not expose separate buttons for manual boost or a wing-mode change. It excludes setup tuning.

## Camera training

See [the visual experiment](VISUAL_PACE.md) for the fitting commands and data checks. The 35 and 55 labels denote target ceilings in metres per second. The original visual target was 20 m/s. Training augments motion and changes the target speeds by bend. The underlying recurrent model remains frozen. Neither speed setting guarantees a clean drive.

## Motion training

1. Use the [original physics](../scripts/pace/physics.ts) and RISE geometry without rendering for fast training. The privileged demonstrator calls the game's planner during collection. The car still executes external actions. The code varies the requested line and speed. The parameter named `grip` changes the planner's *assumption* about available grip. It never changes the car or road.
2. Reject any reference with a departure, reversal, contact or missing lap. Retain only speed, yaw rate, steering and signed pedal as training examples. Yaw rate is how quickly the car turns. This stage needs no public lap or ghost data.
3. Integrate speed and yaw rate with the trapezoidal rule. This gives an internal estimate of travel distance and heading. Fit a piecewise linear curve, called a spline, against that distance. The fit penalizes squared command error and large changes between adjacent coefficients. The parameter `lambda` sets the smoothing penalty. The model has one knot per training decision. It can memorize this particular lap in detail.
4. On a new drive, start the two estimates at zero. Compare actual speed, turn rate and accumulated heading with the fitted values at the estimated distance. Use a speed correction on the pedal. Use turn-rate, heading and accumulated lateral-error corrections on the steering. The [readout](../scripts/pace/readout.mjs) accepts only the two measured motion values. It receives no game coordinates, route progress, lap clock, teacher calls or saved car positions.
5. Change the demonstration and feedback settings. Score the resulting fitted drivers against one another in the training simulator. A clean lap ranks before a failed one. Break ties by the lower time. Freeze the model before each browser run. All four browser tests are development measurements on the training circuit.

The motion policy is close to a learned sequence of commands. The feedback equations are hand-designed. The [feedback experiment](../evidence/pace/feedback-screen.json) keeps each fitted sequence, its odometer and its initial conditions. It removes the correction terms. All four models left the road without them. This check ran in Node. Only the browser runs count for the reported video results. Neither model establishes a mathematical minimum time.

## Reproduce the quickest training fit

Start in a fresh recursive checkout. Follow [step 1 of the game instructions](RUN_GAME.md) for the local dependencies, original game server and Chrome. Keep the game server running. The following commands use the existing environment in another terminal at the project root. Use a new run directory for each experiment.

```sh
export PATH="$PWD/node_modules/node/bin:$PATH"
export PYTHONPATH=python
export CORSA_GAME_URL='http://127.0.0.1:3015/play?sim=main&lc26engine=rigid&track=rwanda_official_short&research=1'
mkdir -p runs
bash scripts/pace/search.sh evidence/pace/best-fit.json runs/fast-fit
python scripts/pace/drive.py runs/fast-fit/*.json runs/fast-drive
python scripts/pace/audit_motion.py runs/fast-drive --output runs/check.json --require-lap
python scripts/pace/overlay.py runs/fast-drive runs/fast.mp4
python scripts/pace/overlay.py runs/fast-drive runs/fast.mp4 --verify
```

The fit uses the bundled LC26 and track. It needs no external dataset, online service or GPU. The browser must support the original High graphics settings. A successful fit writes a single JSON checkpoint into the new folder. The summary file ending in `.jsonl` is separate. The browser records from reset, including the approach to the timing line. Its video plays at simulation speed. Inference and capture can take longer. Omit `--require-lap` to inspect failed runs. Preserve all attempts. Small numerical differences in a new runtime can affect the outcome.

The [full search ledger](../evidence/pace/search.jsonl) lists each reference and candidate with its training result. Rows without `trial` are privileged references. Each trial's hash identifies a fitted checkpoint. [Selected configurations](../evidence/pace/selected.json) are in browser-run order. To repeat the feedback screen, supply a JSON object with a `checkpoints` array of absolute model filenames as the first argument to `search.sh`. Choose a fresh output folder.

## Collect high-speed images for further training

To create a fresh dataset, use the same environment, game server and project root as above. Allow room for four complete videos and the arrays. The command records new laps. It does not need weights or video downloads from the release.

```sh
bash scripts/pace/collect_fast.sh runs/fast
```

The [exporter](../scripts/pace/prepare_motion.py) independently audits the new recordings with `--fresh`. With no flag it requires the exact original runs. Each folder from `race01` to `race04` contains one run. The exporter checks each image hash and checks that command number *t* matches the next observation's request and all 20 physics ticks. It requires four clean laps. Inspect failures before training. Preserve the original runs, then try a new folder.

Use NumPy to read one training episode.

```python
import numpy as np

with np.load("runs/fast/high-speed-data/race04.npz", allow_pickle=False) as episode:
    image = episode["image"][:-1]
    motion = episode["proprio"][:-1]
    steering_and_pedal = episode["action"]
    next_image = episode["image"][1:]
    assert len(image) == len(motion) == len(steering_and_pedal) == len(next_image)
```

The [data schema](../evidence/pace/high-speed-data.json) identifies the motion driver as the source. Use the requested commands as imitation targets. Use applied game inputs for analysis. Keep the four sequences separate. They are closely related successful laps and supply few recovery examples. Do not represent them as privileged demonstrations or new validation data. The visual models in this study used only the earlier seven demonstrations.

## Compare two real runs

After a clean Dreamer evaluation, use its `episode-000` folder. The second command below builds a local player that lets the viewer switch drivers at the same distance. It displays speed, throttle, brake, steering and sectors. The last two commands render and verify a split-screen excerpt aligned to the first recorded frame after each car crosses the timing line. Both videos play at 1× simulation speed. Each start can differ from the exact crossing by less than 40 ms.

```sh
mkdir -p runs/review
cp runs/fast-drive/native-canvas.mp4 runs/review/fast.mp4
cp runs/eval35/episode-000/native-canvas.mp4 runs/review/visual.mp4
python scripts/pace/player.py runs/review --driver Motion runs/fast-drive fast.mp4 \
  --driver Dreamer runs/eval35/episode-000 visual.mp4
python scripts/pace/overlay.py runs/eval35/episode-000 runs/compare.mp4 \
  --beside runs/fast-drive --seconds 28
python scripts/pace/overlay.py runs/eval35/episode-000 runs/compare.mp4 \
  --beside runs/fast-drive --seconds 28 --verify
```

The local player reads the native video files next to `Watch-RISE.html`. The reports and videos on GitHub suffice to compare timings. Exact input and controller replay also require the locally retained weights and run logs.

## What a stronger test would require

The public leaderboard shows achieved times. Its fastest entry is a target. It cannot prove the quickest possible lap. The observed peak speed depends on the length of the straight, the exit speed, drag, gearing and energy deployment. Grip limits how much a car can brake and turn at once. A faster peak can cost time if the car misses the next corner.

Before testing another circuit, collect high-speed RISE camera runs with different entry speeds and controlled lateral errors. Include recovery attempts and early failures. Train the camera driver with these examples. Keep runs from new starting offsets and speeds separate for validation. Score the completion rate before lap time. Multiple seeds and randomized starts would measure reliability. The four fixed-start motion runs use different fits and cannot estimate that rate.
