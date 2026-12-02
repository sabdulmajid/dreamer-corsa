# Exact-step physics runner

This process runs the pinned LibreCorsa Liana physics without a browser or wall-clock timer. A renderer can turn each returned pose into a camera image. Dreamer receives the image and on-board speed and yaw rate through the separate Python adapter.

Run from the project root after `npm ci`:

```sh
TSX_TSCONFIG_PATH=packages/sim-runner/tsconfig.json \
  ./node_modules/node/bin/node --disable-warning=THREE_CJS_DEPRECATED \
  --import tsx packages/sim-runner/server.ts
```

Send one JSON object per line on standard input. Standard output contains one reply per request. Diagnostics use standard error. The process owns exactly one environment because the upstream active-track module has global state. Use separate processes for parallel environments.

## Requests

Request IDs must be increasing non-negative safe integers. An exact, byte-identical retry of the last successful request returns the cached reply. An earlier ID, or the same ID with different content, is rejected. A rejected request does not consume an ID or advance the physics. Clients must serialize requests.

```json
{"id":1,"method":"reset","params":{"seed":17,"track_id":"oval_train_001","mode":"agent","max_steps":12000,"initial_speed_mps":5,"random_start":false}}
{"id":2,"method":"step","params":{"action":[0.1,0.5]}}
{"id":3,"method":"close"}
```

`reset` defaults to the values shown, except the default seed is zero. It constructs a new car and track environment. It checks road collider coverage across the track. It returns tick zero, reward zero, and false terminal flags. `random_start` selects a centerline start distance with the reset seed. It does not change the track geometry.

`step` accepts `[steering, signed_pedal]`. Positive steering is right. Positive pedal is throttle. Negative pedal is brake. Values are clipped to `[-1,1]`. Non-finite values and other shapes are rejected. Each accepted action runs exactly twenty 2 ms physics ticks, including a final action that contains a failure. Steering still has the physical steering rate limit. Automatic gearbox, automatic clutch, and the fixed `semi_pro` assistance setting are enabled. The Liana uses ABS and no traction control. Gamepad steering assistance and automatic recovery are disabled. Weather is clear noon with no time progression. Tyre wear and fuel use are disabled; the remaining full realism settings remain enabled.

`close` replies with `{"id":3,"ok":true,"closed":true}`, then exits. Requests larger than 64 KiB are rejected. Errors have `ok:false` and `error:{code,message}`. The caller must reset after an episode ends.

## Result

Reset and step replies are flat objects. There is no nested `result` key.

```text
id, ok
state:
  episode_id: integer, increases on each reset in this process
  step_id: integer, increases once per accepted action
  tick: integer, increases by 20 per action
  sim_time: seconds, exactly tick * 0.002
  position: [x,y,z] in world metres
  quaternion: [x,y,z,w]
  speed_mps: forward vehicle speed, metres/second
  yaw_rate: radians/second; positive is a right turn
  requested_action: clipped [steering,signed_pedal]
reward: signed valid progress in metres; terminal failure subtracts 10
terminated: task completed or failed
truncated: time budget reached without a terminal event
info: evaluator data, not a policy observation
```

The vehicle model uses local `+X` left, `+Y` up, and `+Z` forward. Its position is the model origin at the road. There is no presentation extrapolation. `info.track_glb_path` is relative to `assets/tracks`, for example `oval_train_001/track.glb`. It is not a local absolute path.

`info` records the track hash and split, episode seed, start settings, assistance settings, timing, route and valid progress, lap count and validity, checkpoint count, off-track and contact time, controller identity, and termination reason. `observed_controls` contains the simulator steering state and telemetry pedal channels. It is a diagnostic field. It must not be treated as a complete record of the reference controller's processed inputs. The agent's conditioning action is `state.requested_action`.

## Lap scorer and evidence

The scorer uses signed route progress. Every 2 ms tick checks that projected route movement is plausible for the physical displacement. A large route jump fails the episode. Progress is awarded only on the valid road surface. Sixteen ordered route-distance checkpoints and at least one full route length are required. A road departure invalidates the lap. A continuous departure of 0.4 seconds terminates it. A collision, an invalid progress jump, non-finite state, or ten seconds below 0.5 m/s also terminates it. Every failure invalidates the lap. Progress accumulated before failure stays in the diagnostic record.

A learned valid-lap claim requires all of these fields together:

```text
mode == "agent"
controller_kind == "external_agent"
termination_reason == "lap_complete"
lap_valid == true
lap_count == 1
completed_checkpoints == 16
```

`mode:"teacher"` enables the privileged built-in driver, capped at 16 m/s. It returns `controller_kind:"librecorsa_builtin_reference"`. This mode checks the track and pipeline. It is not Dreamer, imitation learning, a learned baseline, or evidence of learned driving. The default is `agent`.

The scorer is a small-circuit research scorer. Its checks do not establish benchmark validity for arbitrary imported, branching, overlapping, or self-intersecting tracks. Generated v1 tracks are flat, closed, non-intersecting analytic shapes. A complete physics checkpoint and branch restore are not provided. Replaying saved poses can reproduce the visible camera path, but cannot restore hidden tyre and drivetrain state.

## Checks

```sh
TSX_TSCONFIG_PATH=packages/sim-runner/tsconfig.json \
  ./node_modules/node/bin/node --disable-warning=THREE_CJS_DEPRECATED \
  --import tsx tests/sim/smoke.ts

TSX_TSCONFIG_PATH=packages/sim-runner/tsconfig.json \
  ./node_modules/node/bin/node --disable-warning=THREE_CJS_DEPRECATED \
  --import tsx tests/sim/transport.ts
```

The physics check verifies timing, repeated reset/action-prefix equality, control signs, time truncation, real off-track failure, teleport rejection, and a valid reference lap on each initial shape. It writes `work/verification/sim-smoke.json` and per-track physics validation. Equality is a measured result for this runtime and action prefix. Cross-platform bitwise determinism is not claimed.

The minimal Node install can execute these checks. A full TypeScript check follows upstream type imports into optional React, internationalization, sky, and post-processing modules that this project does not install. It currently fails on those missing upstream dependencies. Do not report it as a passing full source typecheck. No upstream source patch is required by this runner.
