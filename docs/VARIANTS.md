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

**Reproduction limit.** The default check requires the original private v0.4 student. It verifies the checkpoint, configuration and training record against [the frozen pair](../evidence/distill/frozen-pair.json). Load only trusted checkpoints. The [training guide](../scripts/distill/fit.md) explains how to train a new student. A new fit needs a separate protocol and results.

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

## Check pace A on the same courses

We chose pace A from the [RISE comparison](../evidence/limit/plan.json) before driving it on the two courses. The RISE time comparison and this development check answer different questions. A faster RISE lap need not transfer to different bends. The [identity check](../scripts/variants/drivers.py) matches the checkpoint, configuration and training record against [the three trained drivers](../evidence/limit/training.json). Each uses the same checkpoint directory name. The file hashes distinguish them.

Both pace A drives ended in a collision. Both reached higher speeds. The change in on-road distance had a different sign on each course. All 549 applied commands matched a fresh replay. Course files, browser code, rendering worker and reset settings matched the original study.

| Layout | Pace A on-road metres from reset | After line | Timed distance | Peak from reset | Peak gain over v0.4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seed 0 | 530.515 | 275.511 m | 10.179% | 183.37 km/h | +33.32 km/h |
| Seed 1, mirrored | 316.394 | 191.392 m | 8.593% | 184.77 km/h | +28.07 km/h |

The mirrored course shows one concrete failure. The first observation with time off the road arrived at tick 4,360 (8.720 s). Applied braking first exceeded 5% at tick 4,361 (8.722 s). This order shows late braking on that approach. It cannot tell us whether earlier braking alone would have saved the turn.

Pass `--pace a`, `--pace b`, `--pace c` or `--pace d` to each command. Keep the same two layouts, observations, reset and 3,000-command limit as the v0.4 development runs. Keep all failures separate from reference data. The example uses profile A and its original actor directory.

```sh
pace=a
actor="/path/to/pace-fits/$pace/actor"
for i in 0 1
do
  track="$course"
  if [ "$i" = 1 ]; then track="$other"; fi
  output="runs/generated/pace-$pace-$i"
  .venv/bin/python scripts/variants/development.py preflight "$actor" "$track" "$output-check" --pace "$pace" || exit 1
  .venv/bin/python scripts/variants/development.py drive "$actor" "$track" "$output" --pace "$pace" || exit 1
  .venv/bin/python scripts/variants/development.py verify "$actor" "$track" "$output" --pace "$pace" || exit 1
done
.venv/bin/python scripts/variants/compare.py "runs/generated/pace-$pace-0" "runs/generated/pace-$pace-1" \
  "runs/generated/pace-$pace.mp4" --pace "$pace"
```

To check the braking order, inspect the private state log after verification. The first observation after a departure can lag the event by up to one camera interval (40 ms).

```python
import json
from pathlib import Path

log = Path("runs/generated/pace-a-1/states.jsonl")
rows = [json.loads(line) for line in log.read_text().splitlines()]
print(next(r["state"]["tick"] for r in rows if r["info"]["off_track_time_s"] > 0))
print(next(t["tick"] for r in rows[1:] for t in r["info"]["applied_controls_per_tick"]
           if t["brake"] > 0.05))
```

Rechecking a recorded drive compares the results with the previous audit. The original v0.4 files remain valid under the launcher hash from commit `0fc57ce`. The original pace A recordings must match the launcher and driver registry from `f17a444`. Pace D requires the newer launcher and registry.

## Explore pace D separately

Pace D was a [follow-up](../evidence/limit/followup.json) after B and C left the road near turn 7 on RISE. The [D training record](../evidence/limit/d-training.json) identifies its weights. D saw the same training inputs as the other pace drivers. We repeated the two exposed development courses with the same reset and sensors. For the commands above, set `pace=d` and point the actor path to the original D fit.

Both attempts ended in collisions. A fresh process reproduced all 534 executed commands exactly. D reached higher speeds than A. It lost 3.273 m of on-road progress on seed 0 and gained 1.541 m on the mirrored course. Neither change demonstrates better transfer.

| Layout | Pace D on-road metres from reset | After line | Timed distance | Peak from reset |
| --- | ---: | ---: | ---: | ---: |
| Seed 0 | 527.242 | 272.238 m | 10.059% | 188.16 km/h |
| Seed 1, mirrored | 317.935 | 192.932 m | 8.663% | 194.09 km/h |

D applied more than 5% brake for 360 ms on seed 0 before the last on-road observation. On the mirrored approach, it exceeded 5% for only 40 ms and peaked near 5.7% during that interval. It was still doing 193.12 km/h at the last on-road observation. This points to a specific training need. Include more demonstrations of braking before both left and right turns at high approach speeds.

To reproduce the durations, use the state-log example above with `pace-d-0` and `pace-d-1`. Count only complete observation intervals before the first recorded departure. Each physics tick takes 2 ms.

```python
off = next(i for i, r in enumerate(rows) if r["info"]["off_track_time_s"] > 0)
brake = [t["brake"] for r in rows[1:off] for t in r["info"]["applied_controls_per_tick"]]
print(2 * sum(b > 0.05 for b in brake), max(brake), rows[off - 1]["state"]["speed_mps"] * 3.6)
```

## Isolate a top-speed measurement

The same converter can build a flat oval with 350 m of straight road immediately before the line and 6,000 m immediately after it. The separate `bench` split excludes that fixture from training and controlled tests of new venues.

```sh
bench=$(.venv-tracks/bin/python scripts/variants/generate.py --out runs/generated --straight-m 6000)
node --import tsx scripts/limit/straight.ts "$bench"
node --import tsx scripts/limit/straight.ts "$bench" --rise-altitude
node --import tsx scripts/limit/straight.ts "$bench" --low-drag
node --import tsx scripts/limit/straight.ts "$bench" --rise-altitude --low-drag
```

The fixture starts 180 m before the line at 5 m/s. It holds full throttle and uses position feedback to stay on the straight. The actor never receives this feedback. The altitude option changes the air density calculation without changing the road geometry. The low-drag option presses the wing control when the game permits it. The research actor has no such button.

| Air density setting | Normal wings | Low drag when available |
| --- | ---: | ---: |
| Sea level | [305.162 km/h](../evidence/limit/straight.json) | [337.959 km/h](../evidence/limit/straight-x.json) |
| RISE altitude, 1,328 m | [316.264 km/h](../evidence/limit/straight-rise.json) | [345.776 km/h](../evidence/limit/straight-rise-x.json) |

These peaks are temporary. At sea level with normal wings, the car peaked after 756 m with 652 kJ left in its energy store. By 6 km it had 20 kJ left and its speed had fallen to 235.251 km/h. The electric drive reduces power as the store drains. The straight cannot establish a hard speed limit or a minimum lap time.
