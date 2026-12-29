# Learn a racing line from onboard images

The camera predicts where a demonstrated path goes over the next 8, 16 and 32 metres. A path point is the lateral distance to the left or right of the car’s current heading. The driver can start away from the expert path. Its targets then show how to move back towards it.

The base [Dreamer Corsa driver](../../docs/MODEL.md) provides the recurrent world model and the policy that requests steering and pedals. Both keep their released weights. Only the visual network receives training updates. The future path is a supervised prediction. The driver does not search imagined futures.

## What changed

1. [Prepare demonstrations](labels.py). Match a recording to its next three positions by distance travelled. Rotate those positions into the current car’s coordinates. For views taken from earlier student drives, align the three expert trajectories by track progress offline. Express their paths relative to the student. Exclude incidents, incomplete future segments and target points behind the car.
2. [Add two training circuits](other_roads.py). Use four clean recordings from Arc Park and Switchback. Their older camera followed road edges. These examples teach the new camera to handle a different appearance and speed range. They do not demonstrate the fastest line on those layouts.
3. [Replace the centreline speed limit](fit.py). Start with the demonstrated speed. Add 1 m/s and 80% of the demonstrated change over the next 8 m. Limit the added change to −5 through +2 m/s. Reduce the target by 0.85 m/s for each metre of lateral error beyond the first metre, up to 7 m of excess error. Clip the final target to 15–85 m/s.
4. [Train the camera](net.py). Transfer the released image encoder and two output columns. Expand the last hidden layer from 16 to 48 units. Predict bend, speed relative to 20 m/s, three lateral positions and the current lateral offset. The fit log calls the second channel speed_mps. Add 20 m/s to recover the absolute speed. The offset is an auxiliary training task.
5. [Drive](policy.py). Use rows 12–35 of the 64 × 64 RGB frame and the current speed to select how far to look along the learned path. Interpolate the curvature estimates for the two surrounding points. Blend 65% of this result with 35% of the directly predicted bend. The original actor receives the resulting visual features, current motion and recurrent state. It issues one steering value and one signed pedal value every 40 ms.

The selected camera blend uses 40% new and 60% released estimates. Before mixing, the old target can exceed the new speed estimate by at most 4 m/s. This cap also applies to smaller blends. Only the separate original control run tests the unchanged driver. The game receives no corrections from a track guide.

## Training split

| Source | Eligible frames | Use |
|---|---:|---|
| Three Motion laps on RISE Short | 7,214 | Expert path, bend and speed |
| Sixteen earlier RISE attempts | 35,120 | Expert paths relative to other car positions |
| Four laps on two generated training circuits | 8,923 | Additional road shapes and speeds |
| **Total** | **51,257** | **4,000 updates of 64 examples** |

The training sampler draws 20 expert, 22 relabelled and 16 generated examples, plus six tight turns per update. It mirrors half the examples in expectation, reverses signs for directional labels and varies image exposure. The fit uses no public leaderboard replay, test geometry or Motion 01 frames. Highly related frames are not independent observations. A new inference seed on RISE still uses a familiar track.

## What the driving tests showed

The selected camera reduced the mean distance to the demonstrated line from 2.26 m to 1.37 m over the first 3 km of RISE Short. It reached that point 1.55 seconds earlier on average. We chose this common distance after observing failures. The three matched tests used the same game and starting camera image within each pair. Seed 4 used an RTX 2080 Ti. Seeds 5 and 6 used a GTX 1080.

The new driver left the track on all three attempts. The original completed one in 1:45.642. On two new layouts both drivers collided. Keep the release weights for normal use. These partial times do not establish a faster lap or successful transfer.

A [separate test](edge_test.py) used fixed road-edge guidance on a third, shorter layout. The [camera correction](fusion.py) could change the estimated curvature by at most 0.0015 per metre and speed by at most 0.75 m/s. Both drivers finished. The correction added 0.192 seconds on that layout. It did not establish a speed benefit.

## Drive with the experimental camera

Run `make setup` in the [main repository](../../README.md#run-the-driver) first. Use the same computer for the drive and the independent command check. The example uses seed 7. This was a failed development run on the Mac. A fresh run can differ.

The harness keeps the original game clock, 500 Hz physics, 5 m/s start speed and 200 m approach. The folder name ending in `-stock` means the policy outputs pass through unchanged. The result’s camera, model digest and mix identify the candidate.

```sh
export PYTHONPATH=python:.
py=.venv-driver/bin/python
mkdir -p runs/weights
model=runs/weights/line.npz
curl -fL https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.1.0-alpha.1/line.npz -o "$model"
"$py" -B evidence/line12/verify.py --model "$model"
"$py" -B -m scripts.line12.run --model "$model" --mix 0.4 --out runs/line-demo --seed 7
"$py" -B -m scripts.line12.run --model "$model" --mix 0.4 --out runs/line-demo --seed 7 --verify
"$py" -B -m unittest scripts.line12.test_camera scripts.line12.test_labels scripts.line12.test_roads
```

The [separate transfer evaluator](roads.py) disables the simulator teacher and keeps both new track parents out of model selection. It checks the initial controls, the simulation clock and every saved command. Report a clean lap only after a valid timing-line crossing. A partial drive cannot establish a lap-time improvement.

## Rebuild from the original training archives

Run from the repository root after [setup](../driver/README.md). These commands use the local research archives. They require the earlier camera and state recordings. The simulator and the small release model alone do not contain that data. Use fresh output directories. Keep the archives, checkpoints and game captures outside Git.

```sh
export PYTHONPATH=python:.
py=.venv-driver/bin/python
weights=runs/weights/lc26-rise-v1.npz
data=../line-data-rebuilt
"$py" -B -m scripts.line12.labels --motion ../pace --student-root .. --out "$data"
"$py" -B -m scripts.line12.other_roads --root .. --out "$data"
"$py" -B -m scripts.line12.fit --data "$data" --weights "$weights" --output ../line-rebuilt --updates 4000 --seed 367
```

The trainer checks all three input archives by digest. For a GPU job, add `--gpu` inside the GPU allocation. Use `--pilot --updates 30` in a separate directory first. Different devices can produce different weights.
