# Dreamer Corsa

A visual driving research project built on LibreCorsa and DreamerV3.

The target experiment trains a driver on original generated circuits, evaluates it on excluded circuit geometries, and shows the world model's predicted images beside the actual future images. The camera sees the road. It does not receive a map or racing line.

**Status: implementation and validation in progress. There is no learned full-lap result yet.**

Verified so far: original training, validation, and test tracks; exact 500 Hz physics with 25 Hz actions; synchronized camera capture; and native Dreamer optimizer updates using actual simulator observations on an RTX 3090. Checkpoint reload, action-aligned prediction export, recorded video playback, and a fresh public checkout also passed. See the [measured integration records](evidence/integrity-v1/README.md). The short checkpoint test completes no lap. These checks do not establish driving performance.

## Project structure

| Path | Purpose |
| --- | --- |
| `vendor/librecorsa` | Pinned simulator fork, as a Git submodule |
| `vendor/dreamerv3` | Pinned upstream Dreamer source, with its MIT license |
| `tools/tracks` | Original track definitions and generation |
| `assets/tracks` | Small generated track pack and provenance |
| `packages/sim-runner` | Exact-step physics and lap validation |
| `packages/sensor-renderer` | Fixed camera and spectator rendering |
| `python/corsa_env` | Native Dreamer environment adapter |
| `python/corsa_learning` | Training, checkpoint evaluation, and predictions |
| `jobs`, `scripts/compute` | Remote GPU setup and job scripts |
| `tests` | Timing, state, camera, and learning checks |

Read the [research and execution plan](docs/RESEARCH_PLAN.md), [environment contract](docs/ENVIRONMENT.md), and [evidence rules](docs/EVIDENCE.md).

Implementation guides: [track generation](tools/tracks/README.md), [physics protocol](packages/sim-runner/README.md), [training and evaluation](python/README.md), [remote GPU jobs](scripts/compute/README.md), and [recorded video viewer](packages/viewer/README.md).

## Local camera check

Requires Git, npm, and Chrome. The npm lock file installs a project-local Node 24 binary.

```sh
git clone --recurse-submodules https://github.com/sabdulmajid/dreamer-corsa.git
cd dreamer-corsa
npm ci
npm run build:renderer
./node_modules/node/bin/node packages/sensor-renderer/server.mjs --port 8787
```

In another terminal:

```sh
./node_modules/node/bin/node tests/renderer/smoke.mjs 8787
```

The check saves PPM camera images and JSON evidence in `runs/renderer-smoke`. It uses a fixed test control sequence. It is not a learned driver. On Linux, set `CORSA_CHROME_PATH` to the installed Chromium binary. Hardware rendering must be verified before a training run; a successful browser launch alone is insufficient.

## Source and licenses

LibreCorsa source is pinned to [`db2ae4b`](https://github.com/librecorsa/librecorsa/tree/db2ae4b0a8c8fd25ee3ecc0c6f17a64ff29a2580). DreamerV3 source is pinned to [`e01491f`](https://github.com/danijar/dreamerv3/tree/e01491fad6434b2245a3b8ca201dd7faedcc458c). This is an independent research project, not an official LibreCorsa or Dreamer release.

Project integration code uses AGPL-3.0-or-later. Retain upstream copyright and license notices. Dreamer retains its MIT license. Original generated track assets have their own explicit license. Vehicle physics data retains its upstream provenance. No hosted car or circuit model is needed for the core experiment.
