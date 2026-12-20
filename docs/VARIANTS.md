# Generate new circuits for the built-in LC26

A fast lap on one circuit gives many similar images. To teach a driver to brake for unfamiliar bends, change the shape of the road and keep the car and physics fixed. This prototype generates both left and right turns. It can collect camera, motion and control data with LibreCorsa's own reference driver.

The [generator](../scripts/variants/generate.py) creates original, flat training circuits. It uses the pinned LibreCorsa converters to build a 3D model, road and wall collision surfaces, timing line and route data from a single source. Changing only the route coordinates of a finished RISE scene would leave the driver looking at the old road. The generator leaves RISE and all official circuits intact.

## How the geometry changes

A seed chooses a parent circuit. The generator varies the lengths of straights, corner angles and turn radii. Each rounded bend meets both straights at a tangent. A **chicane** is a short detour through alternating turns. The generator inserts one to three chicanes. Four circular arcs and a middle straight return the route to its original position across the road and original heading. `--variant` changes the chicanes. `--mirror` reverses left and right.

Every variant of a parent stays in the same group. The split is fixed by the final decimal digit of the parent seed.

| Final digit | Base corners | Use |
| --- | ---: | --- |
| 0 through 7 | 4, 5 or 6 | Training and development |
| 8 | 7 | Validation for future model selection |
| 9 | 8 | Reserved for a future frozen test |

The reference collector, replay and learned-driver diagnostic accept training circuits only. Register a separate test protocol before using the other families. Hold out whole parent circuits. Random splits of adjacent camera frames or mirrored siblings would give an optimistic estimate of transfer. These families still share the same road style, converter and turn construction.

**Checks.** The generator verifies that each loop closes within 1 mm. It samples the road centre at intervals of 1 m or less. Sections at least 35 m apart along the loop must stay at least 26 m apart at those samples. This leaves room for a 12 m road and the side surfaces. Each physics check probes the road centre and both sides at 1,200 stations. A privileged reference lap then checks the LC26 against the generated collision surfaces.

## Collect a reference demonstration

Start at the project root in a recursive checkout. Install the root and game npm dependencies as in [the setup guide](RUN_GAME.md). Use Node 24, Chrome with hardware WebGL, and FFmpeg with the `drawtext` filter and `libx264`. The track conversion environment uses Python 3.13. The archive command uses the project's separate Python 3.11 environment with NumPy and PyAV. This example assumes macOS.

```sh
export PATH="$PWD/node_modules/node/bin:$PATH"
export CORSA_CHROME_PATH='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
export PYTHONPATH=python:.
export TSX_TSCONFIG_PATH=packages/sim-runner/tsconfig.json
python3.13 -m venv .venv-tracks
.venv-tracks/bin/python -m pip install -r tools/tracks/requirements-lock.txt
mkdir -p runs/generated
course=$(.venv-tracks/bin/python scripts/variants/generate.py --out runs/generated --seed 0)
node --import tsx scripts/variants/validate.ts "$course"
node scripts/variants/collect.mjs "$course" runs/generated/smoke 25
```

Open the start and end PNGs in `runs/generated/smoke`. The one-second check intentionally stops before a lap. For a complete demonstration use a fresh output directory. The second physics check compares every camera-time observation of speed and yaw rate and every requested action with an independent calculation. It rejects a maximum absolute difference of 0.00001 or more in any of those fields.

```sh
episode=runs/generated/demo
node scripts/variants/collect.mjs "$course" "$episode" 5000
node --import tsx scripts/variants/validate.ts "$course" "$episode"
.venv/bin/python scripts/variants/archive.py "$course" "$episode"
```

Use `--seed 1 --mirror` to generate a different parent. Use `--seed 0 --variant 1` to change the chicanes on the first parent. Use a separate output directory for each capture. The generator refuses to replace an existing circuit. Course identities include the complete geometry. Keep the manifest and compare file hashes if you rebuild on a different platform.

The [browser host](../scripts/variants/session.ts) starts the original game class `DriveSession` directly. The [collector](../scripts/variants/collect.mjs) bundles one change to the research bridge in memory. It replaces the RISE-only track check with the exact generated training ID. It serves page assets locally through Playwright. No game server or leaderboard connection is needed. The car, physics, sky and TV pod camera use the game code. The course lacks the buildings, detailed textures, kerbs and elevation of an official venue.

## Use the data

Only a complete reference lap with zero departures and zero contact can pass the [archive checks](../scripts/variants/archive.py). The checks verify the hashes, video frame count and timing. They also verify the ordering of the numerical samples and the saved archive contents. Keep the source records, model files and per-action data local. The video shows the **reference driver** at simulator speed, sampled at 12.5 frames per second. It starts with the reset image and uses every second pre-action frame.

```python
import numpy as np

with np.load("runs/generated/demo/data.npz", allow_pickle=False) as d:
    image = d["image"]        # uint8 [N+1,64,64,3]
    motion = d["proprio"]    # float32 [N+1,2], speed in m/s and yaw rate in rad/s
    command = d["action"]    # float32 [N,2], requested steering and signed pedal
    assert len(image) == len(motion) == len(command) + 1
    # command[i] starts at image[i]. The next image follows 20 physics ticks.
    inputs = (image[:-1], motion[:-1], command)
    targets = motion[1:] - motion[:-1]
```

The policy camera runs at 25 Hz. The archive keeps the final observation without an extra control. Do not allow a prediction window to cross a reset. The reference controller can use the route and targets a conservative pace. These recordings add geometric variety. They cannot establish that a learned driver can complete a new course or corner safely at racing speed.

## Check the frozen driver

We ran the original v0.4 student once on each of two **exposed training circuits**. The reference completed both courses. The student hit a wall on both. This is a development diagnostic. It cannot estimate performance on held-out circuits. No validation or test course supplied data for this comparison.

| Layout | Length | Reference transitions | Student on-road metres from reset | Student on-road metres after line | Timed distance | Peak from reset |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seed 0 | 2,706.54 m | 2,983 | 526.703 | 271.699 | 10.039% | 150.05 km/h |
| Seed 1, mirrored | 2,227.17 m | 2,380 | 322.321 | 197.318 | 8.860% | 156.70 km/h |

The video starts at reset. The approach to the timing line accounts for about 255 m and 125 m respectively. Neither student attempt has a lap time. The two complete reference recordings provide 5,363 training transitions. An interrupted early reference capture was excluded. The seed 0 circuit predates the straight-line option below. Rebuilding it after that change produced identical circuit file hashes.

The [actor](../scripts/variants/development.py) receives a 64 × 64 RGB image, speed, yaw rate and episode flags. It retains recurrent state. Reward stays zero. Track ID, geometry, position and elapsed time stay outside the policy. The [browser controller](../scripts/variants/development.mjs) checks that the reference driver cannot start. It disables autopilot. Each drive starts from 5 m/s and stops at termination or 3,000 commands. The layout seed controls geometry. The separate reset seed is 0 for reference collection and 1 for the student.

**Reproduction limit.** This driver check requires the original private v0.4 student. It verifies the checkpoint, configuration and training record against [the frozen pair](../evidence/distill/frozen-pair.json). Load only trusted checkpoints. The [training guide](../scripts/distill/fit.md) explains how to train a new student. A new fit needs a separate protocol and results.

Use the environment and seed 0 course above. Give the second course a fresh output directory if it already exists.

```sh
student=/path/to/original-v0.4/student
other=$(.venv-tracks/bin/python scripts/variants/generate.py --out runs/generated --seed 1 --mirror)
for i in 0 1
do
  track="$course"
  if [ "$i" = 1 ]; then track="$other"; fi
  output="runs/generated/student-$i"
  .venv/bin/python scripts/variants/development.py preflight "$student" "$track" "$output-check" || exit 1
  .venv/bin/python scripts/variants/development.py drive "$student" "$track" "$output" || exit 1
  .venv/bin/python scripts/variants/development.py verify "$student" "$track" "$output" || exit 1
done
.venv/bin/python scripts/variants/compare.py runs/generated/student-0 runs/generated/student-1 runs/generated/generated.mp4
```

The check replays the saved observations through a fresh policy process. All 631 executed command pairs matched exactly. This establishes the policy output for those observations. It does not repeat the physics run. The [comparison](../scripts/variants/compare.py) shows the original game views at 25 frames per second. Controls show the last applied physics tick before each observation. The first view to stop holds its final frame while the second finishes.

## Isolate a top-speed measurement

The same converter can build a flat oval with 350 m of straight road immediately before the line and 6,000 m immediately after it. The separate `bench` split excludes that fixture from training and controlled tests of new venues.

```sh
bench=$(.venv-tracks/bin/python scripts/variants/generate.py --out runs/generated --straight-m 6000)
node --import tsx scripts/limit/straight.ts "$bench"
```

This measures one full-throttle run under the chosen conditions. It gives no minimum lap time.
