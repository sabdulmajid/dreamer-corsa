# Dreamer Corsa

**Dreamer drove the built-in LibreCorsa LC26 around RISE Motordrome Short in 2:16.254.** The original camera driver took 4:28.162 on the same GPU setup. A separate driver fitted to the motion of this one circuit reached **1:32.820**. The [matching public leader](https://librecorsa.org/api/laps?track=rwanda_official_short&vehicle=lc26&physics=538&limit=1&assists=semi_pro&realism=full&surface=dry) recorded 1:25.688.

**[Watch Dreamer drive](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/dreamer-55.mp4)** · [Compare the old and new camera drivers](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/compare-dreamer.mp4) · [Predicted and actual views](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/futures-55.mp4) · [All videos](https://github.com/sabdulmajid/dreamer-corsa/releases/tag/v0.3.0)

[![Dreamer 55 braking and turning through the Link Hairpin in the original LC26 camera](evidence/pace/dreamer-hairpin.gif)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/dreamer-55.mp4)

Dreamer 55 slows from 141 to 48 km/h at the Link Hairpin. Watch the brake, steering and throttle indicators. [See the full original camera recording](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/lc26-dreamer-55.mp4) or [compare it with the fastest motion lap](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/motion-04.mp4).

| Driver | Clean lap | Peak speed | What changed |
| --- | ---: | ---: | --- |
| Original camera actor | 4:28.162 | 73.2 km/h | Learned a low cruise speed |
| [Dreamer 35](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/dreamer-35.mp4) | 2:54.250 | 127.3 km/h | Learned different targets for straights and turns |
| [Dreamer 55](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/dreamer-55.mp4) | 2:16.254 | 195.0 km/h | Trained for faster entries, braking and acceleration |
| [Motion 04](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/motion-04.mp4) | 1:32.820 | 299.5 km/h | Fitted commands to one lap and added motion feedback |

Both visual models use the original game camera, speed, yaw rate and DreamerV3 state. We retrained the camera estimator and control network. The world model stayed fixed. Its forecasts still had larger image errors than repeating the last view. Each new model completed one timed test on its training circuit. The results leave reliability and transfer to another circuit open.

[Read the timing study and all attempts](evidence/pace/README.md) · [Reproduce a fast lap](docs/RISE_PACE.md) · [Train the camera driver](docs/VISUAL_PACE.md) · [Run on WATcloud](scripts/compute/README.md)

## Earlier camera experiment (v0.2.0)

**A camera-assisted DreamerV3 driver completed two timed laps in LibreCorsa’s built-in LC26.** It drove RISE Motordrome Short in **4:28.160** on a Mac and **4:28.162** on an RTX 3090. On a new circuit, Spielberg Inner, it hit the barrier in all three attempts.

[![Eight continuous seconds of the LC26 braking and turning at RISE](evidence/actual-game-v2/rise-hairpin.gif)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/rise-visual-annotated.mp4)

**[Full lap with timing and controls](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/rise-visual-annotated.mp4)** · [Original game camera](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/rise-visual.mp4) · [GPU repeat](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/rise-replication-annotated.mp4) · [All videos](https://github.com/sabdulmajid/dreamer-corsa/releases/tag/v0.2.0)

This is an eight-second excerpt from the original game camera on the Mac. Each recording starts before the timing line. The same frozen driver stayed on track with zero recorded wall contact on both RISE laps.

The [LC26 model, vehicle physics and RISE files](evidence/actual-game-v2/original-game-check.json) match the original LibreCorsa checkout byte for byte. The [research bridge](https://github.com/sabdulmajid/librecorsa/blob/910669354127b71c3905c8cae0d31aefb695532a/src/lib/research/bridge.ts) passes the driver’s commands to the game and reads the camera and lap clock.

[Review the measurements](evidence/actual-game-v2/README.md) · [Run LibreCorsa and collect data](docs/RUN_GAME.md) · [Train the driver](docs/VISUAL_ACTOR.md) · [Watch a new drive](docs/RUN_GAME.md#watch-a-new-local-drive) · [Inspect the game integration](docs/ACTUAL_GAME.md)

### How did the original camera actor work?

Every 40 ms, the actor takes a 64 × 64 camera image, speed, yaw rate and its own recent history. It chooses steering and a signed pedal command. LibreCorsa advances its normal physics for 20 ticks, then returns the next image. The browser can run without a monitor. The game clock pauses during inference and capture.

The driver combines Dreamer’s recurrent state with a learned estimate of the upcoming bend and speed demand. It learned from RISE demonstrations and recovery examples. The game’s route planner helped generate data. It supplied no controls during evaluation. The driver had no map, racing line, position or track ID. The car retained the game’s semi-pro setup, automatic gears and clutch.

### Could the original actor predict what came next?

[![Recorded LC26 camera and one 1.28-second Dreamer forecast at half speed](evidence/actual-game-v2/rise-future.gif)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/rise-visual-futures.mp4)

[Watch the six RISE forecasts](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/rise-visual-futures.mp4) · [See the first Spielberg collision](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/spielberg-1-annotated.mp4) · [Inspect the shorter Spielberg forecasts](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/spielberg-diagnostic.mp4)

After the drive, Dreamer received the recorded actions and predicted 32 future camera frames. The large image is the game recording. The smaller images compare model input, decoded output and the last observed frame. The actor did not search these videos while driving.

Over six windows of the first RISE lap, Dreamer’s mean absolute error was **33.49** on a 0–255 pixel scale. Repeating the last image scored **12.63**. A lower value is better. The lap establishes control on a familiar track. The test found poor image prediction and no transfer to Spielberg.

## Historical experiment (v0.1.0)

The `v0.1.0` videos used the Liana physics core, a separate renderer, generated tracks and a box-shaped spectator car. Their lap times belong to that earlier experiment. The LC26 results above use fresh game data, the built-in vehicle, the original scene and LibreCorsa’s lap clock.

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

See the [next transfer experiment and model choices](docs/TRANSFER_STUDY.md), [original game contract](docs/ACTUAL_GAME.md) and [evidence rules](docs/EVIDENCE.md).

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
