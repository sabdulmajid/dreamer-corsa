# Dreamer Corsa

A project to train a DreamerV3 driver inside the actual LibreCorsa game, using its built-in vehicles, circuits, and graphics.

**Current status: the original-game integration is verified. Fresh Dreamer training is in progress. No learned full lap in the original game has been verified yet.**

![Original LibreCorsa LC26 and RISE circuit on the RTX 3090](evidence/actual-game-integration/verified-rtx3090-lc26.png)

This first frame comes from the original 1280 × 720 game canvas. The [renderer and data checks](evidence/actual-game-integration/README.md) cover the built-in assets, High graphics, fixed physics clock, teacher isolation and reference laps. Only the reference controller drove those laps.

[Run the original game, import the data and train a driver](docs/RUN_GAME.md) · [See how the research interface works](docs/ACTUAL_GAME.md) · [Review the unseen-track test](docs/protocols/actual-game-v2.json)

The first baseline left the track after 136.23 m on RISE. The [camera-assisted actor](docs/VISUAL_ACTOR.md) and [joint imitation stage](docs/SEQUENCE_IMITATION.md) test two ways to improve steering and braking.

The `v0.1.0` release below is an earlier physics-core experiment. It uses LibreCorsa's Liana physics with original generated tracks, a separate simplified renderer, and a box-shaped spectator car. It does **not** use the game's normal scene, built-in vehicle models, or built-in circuits. Its measured laps apply only to that simplified environment. They do not establish the requested result inside the game.

The correction keeps the original game scene and vehicle. It adds an explicit research control interface, then collects new observations, trains the model, and verifies complete game laps. See [the actual-game integration contract](docs/ACTUAL_GAME.md).

<details>
<summary>Earlier physics-core experiment (v0.1.0): simplified graphics and generated tracks</summary>

## Earlier physics-core experiment (`v0.1.0`)

The driver learns a recurrent world model from simulated driving. Its actor then learns reference and recovery actions through behavior cloning (BC). At evaluation, it receives a front-camera image, speed, and yaw rate. It receives no map, racing line, or reference-controller input.

**Measured result: 3/3 valid laps on an unseen test track with the preselected mean-action policy.** Test laps took **81.00, 81.52, and 81.16 seconds**. The final checkpoint has 4,089 native Dreamer updates and 2,000 actor-only BC updates. This is a demonstration-assisted driver, not a pure reinforcement-learning result.

[![Continuous 81-second unseen-track lap from the Dreamer plus BC mean-action policy](evidence/release-v1/unseen-track-lap.gif)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.1.0/unseen-track-lap.mp4)

The preview shows the complete test lap at simulation speed, reduced to 5 frames per second. The [full MP4](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.1.0/unseen-track-lap.mp4) has 25 frames per second. The large view replays saved car poses; the inset contains the exact recorded camera input. [Download the model, datasets, videos, and portable viewer](https://github.com/sabdulmajid/dreamer-corsa/releases/tag/v0.1.0).

| Action readout | Training oval | Validation oval |
| --- | --- | --- |
| Mean | 3/3 laps, 65.52–65.68 s | 3/3 laps, 59.84–60.20 s |
| Sampled | 3/3 laps, 95.52–96.88 s | 3/3 laps, 87.68–89.36 s |

On the final rectangle, the secondary sampled policy completed **0/3** laps within the fixed 120-second limit. It reached 598.50, 616.02, and 593.15 m of 617.74 m without leaving the track. No limit was extended and no attempt was retried. The [final test record](evidence/release-v1/final-test-rectangle.json) and [independent audit](evidence/release-v1/final-rectangle-independent-audit.json) retain all six outcomes.

All twelve oval laps passed 16 ordered checkpoints with zero off-track time and wall contact. The separate validation geometry was excluded from training. Mean actions were selected from these validation results before the final rectangle test. The three primary rectangle laps also passed all strict checks. Three episodes per condition and one training seed do not establish broad driving reliability.

The world-model videos contain genuine decoded predictions. They did **not** beat repeating the last observed image: mean pixel error was 3.923 versus 0.837 across 48 windows. Good driving here does not establish useful video forecasting.

Read the [results and reproduction guide](docs/RESULTS.md) for training stages, failures, data sources, and the fixed final-test protocol. The [integration records](evidence/integrity-v1/README.md) cover timing, rendering, and a fresh public checkout.

</details>

## Project structure

| Path | Purpose |
| --- | --- |
| `vendor/librecorsa` | Original game, assets, and fixed-step research bridge in a pinned fork |
| `vendor/dreamerv3` | Pinned upstream Dreamer source, with its MIT license |
| `tools/tracks` | Original track definitions and generation |
| `assets/tracks` | Small generated track pack and provenance |
| `packages/sim-runner` | Earlier simplified experiment's physics adapter |
| `packages/sensor-renderer` | Earlier simplified renderer; not used by the actual-game integration |
| `python/corsa_env` | Native Dreamer environment adapter |
| `python/corsa_learning` | Training, checkpoint evaluation, and predictions |
| `jobs`, `scripts/compute` | Remote GPU setup and job scripts |
| `tests` | Timing, state, camera, and learning checks |

Read the [research and execution plan](docs/RESEARCH_PLAN.md), [environment contract](docs/ENVIRONMENT.md), and [evidence rules](docs/EVIDENCE.md).

Implementation guides: [track generation](tools/tracks/README.md), [physics protocol](packages/sim-runner/README.md), [training and evaluation](python/README.md), [remote GPU jobs](scripts/compute/README.md), and [recorded video viewer](packages/viewer/README.md).

## Run the original game locally

Requires Git, npm, and Chrome. The root npm lock file installs a project-local Node 24 binary.

```sh
git clone --recurse-submodules https://github.com/sabdulmajid/dreamer-corsa.git
cd dreamer-corsa
npm ci
export PATH="$PWD/node_modules/node/bin:$PATH"
cd vendor/librecorsa
npm ci
NEXT_PUBLIC_HOSTED_CONTENT=0 NEXT_PUBLIC_ONLINE_API='' npm run dev -- --hostname 127.0.0.1 --port 3015
```

Open [the local game](http://127.0.0.1:3015/play?track=rwanda_official_short&car=lc26&lc26engine=rigid&sim=main). The original LC26 and RISE assets are included. The empty online API setting keeps research activity off the public leaderboard and usage service.

The [actual-game contract](docs/ACTUAL_GAME.md) describes model observations and evidence. The fork's [research bridge guide](https://github.com/sabdulmajid/librecorsa/blob/910669354127b71c3905c8cae0d31aefb695532a/docs/research-bridge.md) describes fixed-step control and checks. Linux jobs must supply an installed GPU-capable Chromium executable through `CORSA_CHROME_PATH` and verify actual hardware rendering before training.

## Source and licenses

The LibreCorsa fork is pinned to [`9106693`](https://github.com/sabdulmajid/librecorsa/tree/910669354127b71c3905c8cae0d31aefb695532a), based on upstream [`db2ae4b`](https://github.com/librecorsa/librecorsa/tree/db2ae4b0a8c8fd25ee3ecc0c6f17a64ff29a2580). DreamerV3 source is pinned to [`e01491f`](https://github.com/danijar/dreamerv3/tree/e01491fad6434b2245a3b8ca201dd7faedcc458c). This is an independent research project, not an official LibreCorsa or Dreamer release.

Project integration code uses AGPL-3.0-or-later. Retain upstream copyright and license notices. Dreamer retains its MIT license. Original generated track assets have their own explicit license. Vehicle physics data retains its upstream provenance. No hosted car or circuit model is needed for the core experiment.
