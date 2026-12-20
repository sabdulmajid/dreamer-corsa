# Can an LC26 driver learn the pace of a fast demonstration?

The student completed a clean lap of RISE Motordrome Short in **2:10.354**. This cut **5.900 seconds** from the previous camera driver's time. It stayed **37.534 seconds** behind its fastest teacher. Both camera drivers failed to complete either new circuit.

[Full lap with controls](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/rise-student.mp4) · [Original game video](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/rise-original.mp4) · [First 35 timed seconds beside the teacher](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/rise-compare.mp4) · [New circuits](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/transfer.mp4) · [Predicted and actual views](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/futures.mp4)

## Where the student gained time

| Timed measure | [Dreamer 55](../pace/dreamer-55-profile.json) | [Student](rise-profile.json) | [Motion 04](../pace/motion-04-profile.json) |
| --- | ---: | ---: | ---: |
| Sector 1 | 36.230 s | 34.238 s | 23.848 s |
| Sector 2 | 50.056 s | 47.210 s | 35.320 s |
| Sector 3 | 49.968 s | 48.906 s | 33.652 s |
| Lap | 2:16.254 | **2:10.354** | 1:32.820 |
| First speed sample after start | 191.6 km/h | 204.9 km/h | 234.2 km/h |
| Peak sampled speed | 195.0 km/h | **232.7 km/h** | 299.5 km/h |
| Throttle at least 95% | 3.90% | 7.58% | 75.48% |
| Brake at least 5% | 16.65% | 17.06% | 12.50% |

The biggest gain came in sector 2, where the student saved 2.846 seconds. It also carried more speed across the start line. Video time includes the approach. The first timed student sample appears at 6.20 seconds. Watch the speed reach 232.7 km/h at 47.8 seconds. From 54.68 to 57.68 seconds the student slows from about 191 to 81 km/h. The simulator samples speed at 25 Hz for this analysis. The throttle and brake shares use applied controls at 500 Hz.

**Comparison conditions.** One recorded RISE drive per camera driver. Both used a fixed reset, seed 1, mean action, 5 m/s initial speed, the built-in LC26, dry track, semi-pro assists, automatic gears and clutch. Chrome rendered the original game on a WATcloud RTX 3090. The simulator advanced 20 physics ticks per decision. Each clock is the game's own timed lap. No teacher, autopilot, human control or learning ran during evaluation. The public leaderboard received no submission. The fastest teacher is one achieved lap. No optimal time is known.

**Verification.** The student made 3,414 decisions over 136.56 simulated seconds including the approach. We checked 68,280 ticks and 3,415 camera inputs. The game reported no wall contact or off-track time. Reloading the frozen model on the same GPU runtime reproduced every recorded output exactly. A 25-action local launcher check ended at its one-second limit. It has no lap result and is excluded from the timed comparison.

[Game audit](rise-audit.json) · [Policy replay](rise-policy-replay-audit.json) · [Run settings and forecast scores](rise-results.json) · [Continuous video record](rise-student.json) · [Comparison record](rise-compare.json) · [Forecast record](futures.json)

## How training worked

**Distillation** uses an experienced driver to teach another model. Motion 04 uses a sequence of commands fitted to RISE, with feedback from vehicle motion. The student must infer how to drive from the current view, motion and its history. We chose conservative speed targets for this first transfer test.

1. **Record.** Match the built-in camera, speed and yaw rate with each requested action and its next observation. Check every recording against the native clock, applied controls and policy replay. Three verified fast runs supplied 7,439 transitions. Reserve a fourth RISE run for prediction tests.
2. **Update the world model.** The baseline and the student started from the same original Dreamer checkpoint. The student received 156 additional offline updates to the image encoder, recurrent dynamics and decoder. The earlier count of 1,003 Dreamer updates did not change. No new reinforcement learning step ran.
3. **Train the camera.** Combine the three fast runs with 44,202 earlier reference and recovery examples. A small network estimates steering curvature and a target speed. Training labels use track distance, 84% of the median teacher speed and limits for turns, braking and acceleration. The target ceiling was 66 m/s. The running vehicle had no imposed speed cap.
4. **Train the actor.** The actor maps its inputs to steering and one signed pedal command. Its 8,500 supervised updates each mixed 16 direct teacher commands and 240 feedback targets. For 180 targets we perturbed speed and yaw to teach corrections. The actor used the updated world state and a separate path from the camera. The world model stayed fixed during this stage.

Training took place in a working tree with uncommitted edits. The [training record](training-check.json) identifies the four fitting scripts and before/after weights by hash. The [dynamics](dynamics.json) and [camera](camera.json) records list data identities and settings. Both RISE evaluations used the same clean [evaluation snapshot](https://github.com/sabdulmajid/dreamer-corsa/tree/077342825d27c5825351aa0ea36586280dfc4c44). Transfer used a separate [clean revision](https://github.com/sabdulmajid/dreamer-corsa/tree/ab83d9e3e8769bf3562f324ea8c33a6fe7454100) with the venue checks.

### Did the student copy the teacher's behavior?

We compared each driver with Motion 04 at [1,067 points spaced 5 m apart](rise-alignment.json). The mean absolute speed difference fell from **71.79 to 61.96 km/h**. The average lateral gap changed from 2.21 to 2.20 m. Steering disagreement rose from 0.0284 to 0.0303 on the −1 to +1 scale. Each driver took its own line. These measurements describe the resulting drives. They do not measure the correct steering command for a shared input.

We also changed one input at a time and recomputed each of the student's 3,414 actions. With the camera and memory fixed, increasing the speed input from 2 m/s below the observation to 2 m/s above it reduced the signed pedal command in **99.15%** of cases. It also caused braking in 49.21% of decisions, compared with 2.52% at the lower speed. Increasing rightward yaw from −0.1 to +0.1 rad/s relative to the observation reduced rightward steering in every comparison.

With speed and memory fixed, moving the camera view three pixels right instead of left produced a more rightward command in **94.61%** of decisions. Replacing the camera crop with its mean color changed steering by 0.115 on average. Swapping only the recurrent state with one from half a recording away changed steering by 0.003. The direct camera path had much greater influence under these specific changes. The CPU calculation used for this diagnostic reproduced the original GPU controls within 0.01 on the −1 to +1 scale. The separate GPU replay matched exactly. This test cannot show that the actor needs the world model to finish a lap. The altered combinations can be unrealistic.

[Motion response](rise-feedback.json) · [Student camera and memory response](rise-probe.json) · [Original camera and memory response](baseline-probe.json)

## Can it drive a new circuit?

**Zero clean laps in two attempts for each driver.** Each cell below links to the original continuous game video. On-road progress starts at reset. Only the last column subtracts the approach and gives credit for distance on the timed route. Failed runs have no lap time.

| Venue | Dreamer 55 | Distilled student | Timed distance, baseline → student |
| --- | ---: | ---: | ---: |
| Sachsenring Short, 1,520.29 m | [58.62 m · contact](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/baseline-sachsenring.mp4) | [67.36 m · contact](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/student-sachsenring.mp4) | 3.64 → 12.39 m |
| Okayama Piper, 1,966.13 m | [103.48 m · contact](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/baseline-okayama.mp4) | [519.45 m · off track](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/student-okayama.mp4) | 0 → 239.44 m |
| Spielberg Inner, already exposed | [10.39 m · contact](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/baseline-spielberg.mp4) | [9.81 m · contact](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/student-spielberg.mp4) | Neither crossed the start |

[![Okayama Piper at 5.56 seconds. The baseline hit a wall and the student is still driving.](transfer.png)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/transfer.mp4)

[Watch both new venues at full simulator speed](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/transfer.mp4) · [Video timing and verification](comparison.json) · [Six driving results](transfer.json)

The approach measured 54.97 m at Sachsenring and 280.01 m at Okayama. At Okayama the student reached 187.55 km/h. It covered only **12.18% of the timed route**. At Sachsenring it reached 124.92 km/h and covered 0.82%. Peak speeds in failed attempts describe the approach and short run. They do not measure sustainable pace.

### What kept the test separate?

1. **Separate venues.** All training came from RISE Motordrome Short. Every layout at each new venue was excluded. Spielberg had appeared in a previous study and stays outside the score. The [staging tool](../../scripts/distill/venues.md) checks the official game assets and blocks the reference controller on the test courses. The [load check](load.jsonl) applied zero physics ticks.
2. **One choice before driving.** We published the [pair of checkpoint hashes](frozen-pair.json) in [commit 1d0ec22](https://github.com/sabdulmajid/dreamer-corsa/commit/1d0ec22) before the first policy action at another venue. The [protocol](../../docs/protocols/transfer-v4.json) fixes one start, seed 1, a reset speed of 5 m/s and the mean action. Both drivers ran with CPU inference and Chrome hardware graphics. Each attempt started a fresh process. We kept all failures.
3. **Restricted inputs.** The actor received a 64 × 64 RGB view, speed, yaw rate and recurrent state. Yaw rate measures how quickly the vehicle turns. The model builds its state from observations and its previous controls. The transfer environment zeroed rewards. Its episode flags identify resets and stops. No track ID, map, car position, clock, teacher command or planned speed profile entered the driver.
4. **Independent replay.** The [audit](../../scripts/distill/audit_transfer.py) checked the frozen identities, game revision, assets, recorded physics ticks and camera frames. Reloading the policies from disk reproduced all **726 steering and pedal pairs** across six runs from saved inputs. This checks policy attribution. It does not re-run physics. The audit checked every small policy image, video time and retained lossless endpoint. The intermediate full-resolution frames survive only in compressed video.

These checks restrict the information available at evaluation. A camera can still recognize a landmark. Recurrent state can still encode progress. A single circuit cannot distinguish those strategies from a general rule for braking. These two venues are now exposed. Any future tuning needs a separate final test.

## Did the world model improve?

The world model predicts the next observations after a sequence of commands. The actor chooses the next command. Training changed both, plus the camera network. This experiment cannot assign a lap-time change to any one component.

For each clip we gave the model 32 observations, then 32 recorded commands over 1.28 seconds. It predicted without seeing the next images or motion. We used three matched random seeds and no overlapping clips. The table gives the **mean absolute error** across all 32 future steps. An error of 10 km/h means the predicted speed differed from the actual speed by 10 km/h on average, in either direction. Lower is better.

| Data and method | Speed (km/h) | Yaw rate (rad/s) | RGB (0–255) |
| --- | ---: | ---: | ---: |
| RISE · repeat last observation | 15.22 | 0.142 | 21.26 |
| RISE · original world | 124.34 | 0.245 | 37.67 |
| RISE · updated world | 51.08 | 0.228 | 39.36 |
| New venues · repeat last observation | 19.95 | 0.160 | 18.60 |
| New venues · original world | 52.01 | 0.127 | 38.03 |
| New venues · updated world | 82.04 | 0.121 | 37.22 |

**RISE.** [Run 01](probe.json) contributed 39 clips. We excluded it from fitting. It shares the route and much of the racing line with runs 02–04. Speed error fell 58.9% and image error increased. In a [control check](generalization.json), moving whole command sequences to other clips increased speed error from 51.08 to 55.77 km/h. This shows sensitivity to commands. The simulator would need to execute the different commands to establish their actual outcomes.

**New venues.** The [post-test comparison](paired.json) fed both frozen models exactly the same clips from both drivers. It used all eight complete clips. Six future windows fell entirely before the start line. Five clips came from the student at Okayama. Only its last two windows covered timed driving. These correlated clips describe very early failures. They cannot estimate typical full-lap errors. The [analysis code](../../scripts/distill/paired.py) checks the trajectory hashes and separates runs before making clips.

On the student's own RISE drive, the mean image error was 38.76 versus 13.57 for the last observed frame across six windows. The [prediction video](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/futures.mp4) uses the student's own RISE drive. It shows a different sample from the matched teacher clips above. The predicted images come from the decoder. The game supplies the actual images. The driver does not run a search over predicted videos to select an action.

## How to reproduce the work

1. [Run LibreCorsa and collect RISE demonstrations](../../docs/RUN_GAME.md). [Fit and verify the motion driver](../../docs/RISE_PACE.md). The [four-run manifest](../pace/high-speed-data.json) identifies the training and probe data. It contains file hashes and summary statistics.
2. [Build a new student](../../scripts/distill/fit.md). Start with the small end-to-end check. The pipeline verifies new motion recordings, fits the world model, trains the camera and actor and evaluates the excluded run. Use [WATcloud](../../scripts/compute/README.md) for a GPU game job. The reported fits used local JAX on CPU.
3. [Prepare the transfer app](../../scripts/distill/venues.md). The [freeze checks](../../python/corsa_learning/transfer.py) enforce the published identities and data for this experiment. A new training run needs a new protocol with its own manifests and baseline. Record that choice before driving. The [launcher](../../scripts/distill/cross_venue.py) refuses existing result directories.
4. [Audit the game](../../scripts/evidence/audit_game.py), [replay the controls](../../python/corsa_learning/audit_policy.py), [align by distance](../../scripts/distill/analysis_alignment.py) and [render the comparison](../../scripts/distill/compare.py). The public [video manifest](videos.json) lists byte counts and SHA-256 hashes. The release contains recordings, code and aggregate evidence. It omits model weights, private state logs, training arrays and hosted game assets. A fresh fit can test the method. Exact replay of the archived policy requires the original local files.

### What to test next

Hold the number of training examples and the car settings fixed. Train on several distinct circuits. Include slow entries, late braking, steering corrections and recovery after a missed turn. Use separate validation venues to select speed targets. Compare two students with the same training data and actor recipe. Update the world model in only one of them. Train it to predict **changes** from current speed and yaw rate. Compare errors at 40 ms, 320 ms and 1.28 s against holding the current values fixed. Freeze both models before a fresh multi-start test on whole venues. Rank clean completions first. Compare timed laps only after both drivers finish.

## Verify the release without training

From the project root, use Python 3.11 or later. The first check reads only the public JSON. The second also verifies the eleven MP4 files from the [release](https://github.com/sabdulmajid/dreamer-corsa/releases/tag/v0.4.0). No GPU, model weights or Python packages are required.

```sh
python3 scripts/distill/verify_release.py
python3 scripts/distill/verify_release.py path/to/downloaded/videos
```
