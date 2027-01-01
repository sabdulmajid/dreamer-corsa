# Replay control changes in LibreCorsa

This optional tool computes ground truth for [Dreamer Corsa Bench](../README.md). It uses the LC26 physics engine on RISE Short. It does not render new images or measure a lap time.

## Reproduce the physics labels

From the repository root, use the pinned LibreCorsa submodule and the Node.js 24 runtime from the root lockfile. The standalone replay needs no browser, private recording, model weights or GPU.

```sh
git submodule update --init vendor/librecorsa
npm ci --include=dev --no-fund --no-audit
export TSX_TSCONFIG_PATH="$PWD/packages/sim-runner/tsconfig.json"
node_modules/.bin/node --import tsx --test bench/physics/replay.test.ts
```

Follow [sample generation](../PROTOCOL.md#rebuild-the-sample) to create `runs/my-bench/recording.json`. To rerun only the physics step on that file, use the same shell and run

```sh
node_modules/.bin/node --import tsx bench/physics/replay.ts runs/my-bench/recording.json
```

The command writes one JSON object to standard output. A mismatch ends the command with an error. The tests generate a short sequence of fixed commands directly in the simulator. They check replay alignment, steering direction, pedal limits, drift detection and an off-track event.

## Input and timing

| JSON key | Required value |
| --- | --- |
| `seed` | Integer seed for the session |
| `commands` | One pair per decision, steering and signed pedal in [−1, 1]. Positive values request right steering and throttle. |
| `motion` | Forward speed in m/s and yaw rate in rad/s at reset and after each command |
| `origins` | Unique observation indices. Each must have 32 observations ending there and 32 commands starting there. |

For example, at origin 31 the model observes readings 0 through 31. Command 31 produces reading 32. Each command lasts 20 physics ticks of 2 ms. The last predicted reading is 63.

For each origin, the [replay script](replay.ts) creates a fresh car and session for **every** branch. It requests a 5 m/s flying start and repeats all commands from reset. This reconstructs tyre, transmission, energy and assist history. The car runs with automatic recovery and autopilot disabled. The script checks speed and yaw rate against the recording through the origin and along the unchanged continuation. It rejects a difference over 0.00001 m/s or 0.00001 rad/s, or a failure in the shared history.

## Alternatives and failure handling

| Branch | Shift during the first eight commands |
| --- | --- |
| `reference` | None |
| `brake` / `throttle` | −0.35 / +0.35 on the signed pedal |
| `left` / `right` | −0.10 / +0.10 on steering |

The script clips each request to [−1, 1] and rounds it to float32. For example, a brake shift can reduce throttle without applying the brakes. A throttle shift at full power has no effect. After 0.32 s the simulator resumes the original commands for 0.96 s. The driver cannot correct the changed path. Recorded future commands can indicate upcoming turns, so this test measures response to supplied commands.

The output identifies the input, simulator, [physics helper](../../scripts/pace/physics.ts), track data and mesh. It reports the maximum replay errors. Each case contains its origin and five branches. Each branch records all 32 proposed commands, the resulting motion up to the last successful interval, and a failure or `null`. The physics helper checks for off-track driving, contact and invalid progress at each tick. If it reports a failure, the branch includes its reason and the first failed command number starting at 1. A failure at command 25 leaves 24 motion readings.

RISE Motordrome by Alp Yalay ([LibreCorsa](https://librecorsa.org)). The replay uses the original short layout without changes. [Circuit license](https://github.com/sabdulmajid/librecorsa/blob/910669354127b71c3905c8cae0d31aefb695532a/public/tracks/rwanda_official/LICENSE.md)
