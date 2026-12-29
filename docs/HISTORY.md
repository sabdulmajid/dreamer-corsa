# Earlier Dreamer Corsa experiments

[Current study and videos](../README.md)

## From road edges to racing lines

The films use the model names from each experiment. The links below explain what changed and which circuits the car had already seen.

| Question | Finding | Evidence |
| --- | --- | --- |
| Could a new camera teach a racing line? | The car came closer to the demonstrated path over the first 3 km. It finished none of three matched starts. | [Camera test](../evidence/line12/README.md) · [Turn 13 spin](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.1.0-alpha.1/RISE-Short-turn13.mp4) |
| Would smoothing commands prevent a crash? | With and without the filter, the driver finished two of six starts. | [Control smoothing](../evidence/smooth11/README.md) |
| Could memory help when the camera failed? | A simple fallback finished 22 of 30 trials, compared with 17 for memory repair. | [Camera failures](ROBUSTNESS.md) · [Film with sound](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.0.0/camera-faults.mp4) · [Four-page report](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.0.0/Dreamer-Corsa-study.pdf) |
| Could one driver handle both kinds of road? | A selector used the image to choose road edges or the camera network. One fixed driver finished all five familiar circuits. | [Selector](../evidence/guidance8/README.md) · [Faster settings](../evidence/guidance8/fast/README.md) |
| Did the fast RISE setting always work? | It ran 1:45.766 on a GPU and left the road after Turn 13 in a separate Mac recording. | [Full lap](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.8.1/rise-1.12-gpu.mp4) · [Mac failure](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.8.0/rise-1.12.mp4) · [Timing checks](../evidence/speed8/README.md) |
| Could the car follow the edges of an unfamiliar road? | It completed North Loop and South Loop on its first attempts. The same method failed on RISE. | [Track layouts](../evidence/transfer/README.md) · [Comparison film](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/new-roads.mp4) · [All five circuits](../evidence/matrix8/README.md) |

[![Two earlier drivers approach Turn 7. Select for a nine-second comparison.](media/south-hairpin.gif)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/turn-seven.mp4)

At 3,400 m, the driver on the right used 99.7% throttle at 119.6 km/h. The driver on the left used 1.7% at 104.2 km/h. The car on the right ran wide about 27 m later. The cars also took different lines, so these [readings](../evidence/limit/corner.json) cannot isolate the effect of throttle.

[Film archive](../evidence/showcase/README.md) · [Camera resolution](../evidence/resolution/README.md) · [Memory experiments](STUDIES.md) · [Build a circuit](VARIANTS.md) · [Game interface](ACTUAL_GAME.md)

## Distillation and new venues (v0.4.0)

**Can a camera driver learn a racing line from fast laps and use it on a new circuit?** A DreamerV3 driver trained in LibreCorsa's built-in LC26 cut **5.900 seconds** from the previous driver's RISE lap and reached **232.7 km/h**. It went farther on both new circuits. It finished neither.

**[Watch the full lap](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/rise-student.mp4)** · [Compare teacher and student](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/rise-compare.mp4) · [Two unseen circuits](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/transfer.mp4) · [Predicted vs. actual](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/futures.mp4) · [Study and evidence](../evidence/distill/README.md)

[![The student braking into a corner in LibreCorsa. Instruments show the speed, steering, brake and throttle.](../evidence/distill/student.gif)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/rise-student.mp4)

In the clip, the student slows from 191 to 81 km/h in three seconds. The [original game recording](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/rise-original.mp4) shows the full drive without added instruments. LibreCorsa supplied the graphics, physics and timing.

### What changed on RISE?

| Driver | Clean lap | Peak speed | How it drove |
| --- | ---: | ---: | --- |
| [Dreamer 55](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/dreamer-55.mp4) | 2:16.254 | 195.0 km/h | Previous camera driver |
| [Distilled Dreamer](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/rise-student.mp4) | **2:10.354** | **232.7 km/h** | Updated world model, camera network and actor |
| [Motion 04](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/motion-04.mp4) | 1:32.820 | 299.5 km/h | Teacher fitted to this circuit |

The student improved in every sector. It had **zero wall contact and zero time off track**. Both camera drivers had one timed run under matching settings on a WATcloud RTX 3090. The student still trailed the teacher by 37.534 seconds. The fastest recorded teacher lap sets a comparison point. The optimal lap time remains unknown.

### How the driver learned

1. **Collect fast laps.** A [motion controller](RISE_PACE.md) learned the sequence of steering, throttle and braking commands for RISE. Three of its runs supplied 7,439 transitions. Each transition links the current camera view and motion to one command and the next observation. A fourth lap stayed separate for prediction tests.
2. **Teach the world model.** A world model predicts how the next observations will change after an action. The fast laps trained DreamerV3's encoder, recurrent dynamics and decoder. The student predicted speed more accurately on the excluded RISE lap. [Holding the last speed fixed still did better](../evidence/distill/README.md#did-the-world-model-improve).
3. **Teach the actor.** The actor chooses the controls. It learned from teacher commands and examples of how to correct speed and steering. During a drive it reads a 64 × 64 camera image, speed, turn rate and Dreamer's memory. It chooses steering and a pedal command 25 times per second. This is supervised distillation. No new reinforcement learning step ran.
4. **Check what it uses.** An offline test repeated 3,414 decisions with one input changed at a time. Raising the speed input reduced the pedal command in 99.15% of comparisons. Changing the direct camera view affected steering much more than swapping memory. The [input tests](../evidence/distill/README.md#did-the-student-copy-the-teachers-behavior) leave open how much of the gain required Dreamer's memory.

### Did it transfer?

Both [driver identities and test settings](https://github.com/sabdulmajid/dreamer-corsa/commit/1d0ec22) were fixed before the first driving test at either new venue. No map, track ID, position, clock or teacher command entered the driver. Both used one fixed start per circuit. Visual landmarks can still reveal location.

| Circuit | Dreamer 55 from reset | Student from reset | Student past the start line |
| --- | ---: | ---: | ---: |
| Sachsenring Short | 58.6 m | 67.4 m | 12.4 m before contact |
| Okayama Piper | 103.5 m | 519.4 m | 239.4 m before leaving the road |

**Both scored 0/2 clean laps.** The approach to Okayama's timing line accounts for 280 m. The student covered 12.18% of the timed route. On the same short clips from the new venues, speed prediction error increased. The next experiment needs more varied training circuits and fresh test venues.

[![Camera comparison on Okayama Piper. The baseline has stopped while the student continues.](../evidence/distill/transfer.png)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/transfer.mp4)

[Watch every attempt](https://github.com/sabdulmajid/dreamer-corsa/releases/tag/v0.4.0) · [Check the frozen test protocol](protocols/transfer-v4.json) · [Read the forecast results and limits](../evidence/distill/README.md)

## RISE pace study (v0.3.0)

**Dreamer drove the built-in LibreCorsa LC26 around RISE Motordrome Short in 2:16.254.** The original camera driver took 4:28.162 on the same GPU setup. A separate driver fitted to the motion of this one circuit reached **1:32.820**. The [matching public leader](https://librecorsa.org/api/laps?track=rwanda_official_short&vehicle=lc26&physics=538&limit=1&assists=semi_pro&realism=full&surface=dry) recorded 1:25.688.

**[Watch Dreamer drive](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/dreamer-55.mp4)** · [Compare the old and new camera drivers](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/compare-dreamer.mp4) · [Predicted and actual views](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/futures-55.mp4) · [All videos](https://github.com/sabdulmajid/dreamer-corsa/releases/tag/v0.3.0)

[![Dreamer 55 braking and turning through the Link Hairpin in the original LC26 camera](../evidence/pace/dreamer-hairpin.gif)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/dreamer-55.mp4)

Dreamer 55 slows from 141 to 48 km/h at the Link Hairpin. Watch the brake, steering and throttle indicators. [See the full original camera recording](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/lc26-dreamer-55.mp4) or [compare it with the fastest motion lap](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/motion-04.mp4).

| Driver | Clean lap | Peak speed | What changed |
| --- | ---: | ---: | --- |
| Original camera actor | 4:28.162 | 73.2 km/h | Learned a low cruise speed |
| [Dreamer 35](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/dreamer-35.mp4) | 2:54.250 | 127.3 km/h | Learned different targets for straights and turns |
| [Dreamer 55](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/dreamer-55.mp4) | 2:16.254 | 195.0 km/h | Trained for faster entries, braking and acceleration |
| [Motion 04](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/motion-04.mp4) | 1:32.820 | 299.5 km/h | Fitted commands to one lap and added motion feedback |

Both visual models use the original game camera, speed, yaw rate and DreamerV3 state. We retrained the camera estimator and control network. The world model stayed fixed. Its forecasts still had larger image errors than repeating the last view. Each new model completed one timed test on its training circuit. The results leave reliability and transfer to another circuit open.

[Read the timing study and all attempts](../evidence/pace/README.md) · [Reproduce a fast lap](../docs/RISE_PACE.md) · [Train the camera driver](../docs/VISUAL_PACE.md) · [Run on WATcloud](../scripts/compute/README.md)

## Earlier camera experiment (v0.2.0)

**A camera-assisted DreamerV3 driver completed two timed laps in LibreCorsa’s built-in LC26.** It drove RISE Motordrome Short in **4:28.160** on a Mac and **4:28.162** on an RTX 3090. On a new circuit, Spielberg Inner, it hit the barrier in all three attempts.

[![Eight continuous seconds of the LC26 braking and turning at RISE](../evidence/actual-game-v2/rise-hairpin.gif)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/rise-visual-annotated.mp4)

**[Full lap with timing and controls](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/rise-visual-annotated.mp4)** · [Original game camera](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/rise-visual.mp4) · [GPU repeat](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/rise-replication-annotated.mp4) · [All videos](https://github.com/sabdulmajid/dreamer-corsa/releases/tag/v0.2.0)

This is an eight-second excerpt from the original game camera on the Mac. Each recording starts before the timing line. The same frozen driver stayed on track with zero recorded wall contact on both RISE laps.

The [LC26 model, vehicle physics and RISE files](../evidence/actual-game-v2/original-game-check.json) match the original LibreCorsa checkout byte for byte. The [research bridge](https://github.com/sabdulmajid/librecorsa/blob/910669354127b71c3905c8cae0d31aefb695532a/src/lib/research/bridge.ts) passes the driver’s commands to the game and reads the camera and lap clock.

[Review the measurements](../evidence/actual-game-v2/README.md) · [Run LibreCorsa and collect data](../docs/RUN_GAME.md) · [Train the driver](../docs/VISUAL_ACTOR.md) · [Watch a new drive](../docs/RUN_GAME.md#watch-a-new-local-drive) · [Inspect the game integration](../docs/ACTUAL_GAME.md)

### How did the original camera actor work?

Every 40 ms, the actor takes a 64 × 64 camera image, speed, yaw rate and its own recent history. It chooses steering and a signed pedal command. LibreCorsa advances its normal physics for 20 ticks, then returns the next image. The browser can run without a monitor. The game clock pauses during inference and capture.

The driver combines Dreamer’s recurrent state with a learned estimate of the upcoming bend and speed demand. It learned from RISE demonstrations and recovery examples. The game’s route planner helped generate data. It supplied no controls during evaluation. The driver had no map, racing line, position or track ID. The car retained the game’s semi-pro setup, automatic gears and clutch.

### Could the original actor predict what came next?

[![Recorded LC26 camera and one 1.28-second Dreamer forecast at half speed](../evidence/actual-game-v2/rise-future.gif)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/rise-visual-futures.mp4)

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

[![Continuous 81-second unseen-track lap from the Dreamer plus BC mean-action policy](../evidence/release-v1/unseen-track-lap.gif)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.1.0/unseen-track-lap.mp4)

The preview shows the complete test lap at simulation speed, reduced to 5 frames per second. The [full MP4](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.1.0/unseen-track-lap.mp4) has 25 frames per second. The large view replays saved car poses; the inset contains the exact recorded camera input. [Download the model, datasets, videos, and portable viewer](https://github.com/sabdulmajid/dreamer-corsa/releases/tag/v0.1.0).

| Action readout | Training oval | Validation oval |
| --- | --- | --- |
| Mean | 3/3 laps, 65.52–65.68 s | 3/3 laps, 59.84–60.20 s |
| Sampled | 3/3 laps, 95.52–96.88 s | 3/3 laps, 87.68–89.36 s |

On the final rectangle, the secondary sampled policy completed **0/3** laps within the fixed 120-second limit. It reached 598.50, 616.02, and 593.15 m of 617.74 m without leaving the track. No limit was extended and no attempt was retried. The [final test record](../evidence/release-v1/final-test-rectangle.json) and [independent audit](../evidence/release-v1/final-rectangle-independent-audit.json) retain all six outcomes.

All twelve oval laps passed 16 ordered checkpoints with zero off-track time and wall contact. The separate validation geometry was excluded from training. Mean actions were selected from these validation results before the final rectangle test. The three primary rectangle laps also passed all strict checks. Three episodes per condition and one training seed do not establish broad driving reliability.

The world-model videos contain genuine decoded predictions. They did **not** beat repeating the last observed image: mean pixel error was 3.923 versus 0.837 across 48 windows. Good driving here does not establish useful video forecasting.

Read the [results and reproduction guide](../docs/RESULTS.md) for training stages, failures, data sources, and the fixed final-test protocol. The [integration records](../evidence/integrity-v1/README.md) cover timing, rendering, and a fresh public checkout.

</details>
