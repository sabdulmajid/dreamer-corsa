# LC26 driving and prediction results

Can a driver trained on one circuit finish a lap there and drive on another? The camera-assisted DreamerV3 driver finished RISE Motordrome Short in **4:28.160** on a Mac and **4:28.162** on an RTX 3090. It hit the barrier on all three Spielberg Inner starts. The game recorded each attempt from reset through termination.

![A continuous excerpt from the native LC26 T-cam on RISE](rise-hairpin.gif)

## Recordings

Check the [file sizes and SHA256 hashes for all 19 videos](videos.json). The [original game comparison](original-game-check.json) identifies the vehicle, physics and RISE files. It also compares the same driver’s commands on the Mac and GPU runs at each step.

| Drive | Result | With controls | Original canvas | Forecast |
| --- | --- | --- | --- | --- |
| RISE · visual driver on Mac | 4:28.160 | [Watch](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/rise-visual-annotated.mp4) | [MP4](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/rise-visual.mp4) | [Compare](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/rise-visual-futures.mp4) |
| RISE · visual driver on GPU | 4:28.162 | [Watch](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/rise-replication-annotated.mp4) | [MP4](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/rise-replication.mp4) | [Compare](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/rise-replication-futures.mp4) |
| RISE · baseline | Left track | [Watch](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/rise-01-baseline-annotated.mp4) | [MP4](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/rise-01-baseline.mp4) | [Compare](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/rise-01-baseline-futures.mp4) |
| RISE · joint training | Left track | [Watch](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/rise-joint-annotated.mp4) | [MP4](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/rise-joint.mp4) | [Compare](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/rise-joint-futures.mp4) |
| Spielberg · attempt 1 | Collision | [Watch](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/spielberg-1-annotated.mp4) | [MP4](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/spielberg-1.mp4) | Unavailable |
| Spielberg · attempt 2 | Collision | [Watch](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/spielberg-2-annotated.mp4) | [MP4](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/spielberg-2.mp4) | Unavailable |
| Spielberg · attempt 3 | Collision | [Watch](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/spielberg-3-annotated.mp4) | [MP4](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/spielberg-3.mp4) | Unavailable |

[Short Spielberg diagnostic](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/spielberg-diagnostic.mp4) · Three 0.64 s forecasts prepared after the test. Each official forecast needed 65 frames. Only 35 were available per attempt.

To play all the videos offline, download the MP4 files from [the release](https://github.com/sabdulmajid/dreamer-corsa/releases/tag/v0.2.0) into one folder. In the project checkout, use Python 3.11 or newer. The optional first command downloads the videos with GitHub CLI. The second checks each video against its recorded SHA256 hash and builds `Watch.html` in the same folder. Open the page in Chrome. No simulation software or GPU is required for playback.

```sh
gh release download v0.2.0 --repo sabdulmajid/dreamer-corsa --pattern '*.mp4' --dir runs/videos
python3 scripts/evidence/release_player.py runs/videos
```

## Driving results

The RISE attempts use training geometry. The Spielberg attempts use a separate venue. Episode time includes the approach to the timing line. Only LibreCorsa’s lap clock determines lap time. Every run allowed up to 9,000 actions or 360 simulated seconds.

| Circuit and driver | Policy seed | Actions | Episode | Route progress | Off track | Contact | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [RISE baseline](baseline.json) | 0 | 209 | 8.36 s | 136.23 m | 0.412 s | 0 | Left track |
| [RISE joint training](joint.json) | 0 | 622 | 24.88 s | 143.33 m | 0.404 s | 0 | Left track |
| [RISE visual actor](rise.json) | 0 | 6,984 | 279.36 s | 5,540.16 m | 0 | 0 | Valid lap, 268.160 s |
| [RISE GPU repeat](replication.json) | 1 | 6,984 | 279.36 s | 5,540.17 m | 0 | 0 | Valid lap, 268.162 s |
| [Spielberg 1](spielberg.json) | 271828 | 34 | 1.36 s | 8.235 m | 0 | 0.006 s | Collision |
| [Spielberg 2](spielberg.json) | 271828 | 34 | 1.36 s | 8.249 m | 0 | 0.006 s | Collision |
| [Spielberg 3](spielberg.json) | 271828 | 34 | 1.36 s | 8.231 m | 0 | 0.006 s | Collision |

The timed RISE circuit is 5,340 m. The remaining distance comes from the approach. The 70.322, 105.328 and 92.510 second sectors sum to 268.160 s. The continuous video has 6,985 frames. It includes the initial image and one image after each decision. The MP4 lasts 279.40 s at 25 frames per second. Its last frame shows simulation time 279.36 s. Rendering and inference took longer than simulation time.

The [separate WATcloud repeat](replication-protocol.json) used the same checkpoint, a different sampling seed and an RTX 3090. Its sectors were 70.328, 105.322 and 92.512 s. The two lap times differ by one 2 ms physics tick. Both runs have the same number of 40 ms control decisions. The GPU run used no additional training. Different hardware and seeds change together here. Two laps at the same physical start cannot show that the driver will finish reliably from other starts.

The [declared protocol](../../docs/protocols/actual-game-v2.json) required checkpoint selection on RISE alone. The [selection commit](https://github.com/sabdulmajid/dreamer-corsa/commit/d55384cf2f36c67ecbb20635a17934ec80662705) records the [model and dataset hashes](freeze.json) before the first Spielberg test. Training used no Spielberg observations. The evaluator used the original hosted assets after a source and asset check. It made no model updates and allowed no retries.

Spielberg starts in a narrow right turn next to a barrier. All three attempts hit the left barrier before the timing line. They share a fixed physical start. The random sampling counters start at 0, 1,000,000 and 2,000,000. These attempts test variation in one model’s internal state. They do not sample many starts or many circuits. With 0/3 completions the nominal 95% Wilson interval spans 0–56.2%. This small, related sample cannot estimate general driving reliability.

## What supplied the actions?

The game uses the built-in LC26, the original T-cam, High graphics and the normal WebGL scene. Each action controls steering and a signed pedal for 20 physics ticks of 2 ms. All runs use automatic gear changes and clutch. During evaluation the game disables the teacher, human input, autopilot and automatic recovery.

The [seven RISE demonstrations](datasets.json) contain 44,202 actions. They include clean laps, steering disturbances and recovery to the road center. The reference driver’s 222.992 s lap was a collection check. It is excluded from the learned results. The earlier generated-track data and weights were excluded too.

| Candidate | Learning history |
| --- | --- |
| Baseline | 3 initial Dreamer updates and 1,000 replay updates. Then 1,000 actor imitation updates from clean laps. |
| Joint | Starting from the baseline, 1,000 additional supervised updates to the encoder, recurrent model and actor. Total imitation updates are 2,000. |
| Visual | Starting at 1,003 Dreamer updates, before the baseline imitation stage. A separate camera network trained for 4,000 updates. The actor and its input projection trained for 4,000 imitation updates. [Other Dreamer parameters stayed fixed](visual-actor-integrity.json). |

Only the visual actor completed the first RISE evaluation. The methods use different examples and targets as well as different networks. These results cannot isolate the effect of one architecture change. In development, a separate camera estimator with hand-written control logic helped diagnose rare braking examples. Its first version failed at a bend and a revised version recorded 268.236 s. Neither run used the Dreamer actor. Neither counts as learned Dreamer evidence.

### Did the actor use the world model?

The deployed actor combines a recurrent state from Dreamer with a direct camera and motion estimate. An [offline input check](input-sensitivity.json) recomputed the mean actions on all 6,984 RISE decisions. The maximum absolute difference from the logged steering was below 0.000002. With the recurrent contribution set to zero, steering changed by 0.0896 and pedal by 0.0827 on average. With the direct projection removed, they changed by 0.3957 and 0.4810. Each control ranges from −1 to +1.

The actor responds to both inputs. This test kept the recorded images fixed. It cannot establish whether either input alone could complete a lap. A stronger experiment would train matched drivers on identical examples with and without recurrence, then compare new closed-loop drives.

## Forecast results

![One RISE prediction window, shown at half speed](rise-future.gif)

The world model predicts what the camera will see given the recorded future commands. One saved context state and 32 observed images precede 32 predicted images. Each future covers 1.28 s. A baseline repeats the last observed image. The driver never receives the future recording at decision time.

| Drive | Complete windows | Dreamer MAE | Last image MAE | Dreamer MSE | Last image MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| [RISE baseline](rise-01-baseline-futures.json) | 1/6 | 31.69 | 12.68 | 1,808.43 | 931.36 |
| [RISE joint](rise-joint-futures.json) | 2/6 | 36.13 | 10.65 | 2,315.56 | 719.82 |
| [RISE visual on Mac](rise-visual-futures.json) | 6/6 | 33.49 | 12.63 | 1,922.04 | 886.65 |
| [RISE visual on RTX 3090](rise-replication-futures.json) | 6/6 | 33.64 | 12.75 | 1,942.73 | 895.49 |
| Spielberg, all attempts | 0/18 | — | — | — | — |

MAE measures the average absolute difference between predicted and actual RGB channel values from 0 to 255. MSE averages squared differences. Lower is better for both. The individual drive files above include the errors at each 40 ms step. Different drives cover different scenes, so compare the two methods within a row.

The first RISE visual run gives a useful clue. The [decoder](../../vendor/dreamerv3/dreamerv3/agent.py#L271-L307) scored **30.26 MAE** even on the 192 observed frames that it reconstructed. Its first forecast step scored 32.11. Its last step scored 33.09. A repeated frame scored 5.40 at the first step and 16.79 at the last. Both the observed and future images lose detail. This suggests a useful next experiment. Improve image reconstruction on a separate validation set before increasing the prediction horizon. The observed and future windows show different images, so their error difference cannot isolate the dynamics model.

Each Spielberg attempt has 35 images. The declared test requires 65. A [separate post-test diagnostic](../../scripts/evidence/SHORT_FORECAST.md) used the first 16 observed and 16 future images after context on all three attempts. The short comparison ends at 1.28 s, before contact. It scored 53.58 versus 18.77 for the repeated image. Masking all future observations left the decoder output unchanged. [Diagnostic checks](spielberg-diagnostic.json) are separate from the official scores.

## Verification

| Run | Game and footage check | Replay from saved observations |
| --- | --- | --- |
| Baseline | [209 decisions](baseline-audit.json) | [All outputs matched, diagnostic](baseline-replay.json) |
| Joint | [622 decisions](joint-audit.json) | [Same runtime, exact match](joint-replay.json) |
| Visual | [Original](visual-drive-02-native-audit.json) and [annotated](rise-visual-audit.json) | [Diagnostic](visual-drive-02-policy-replay.json) and [byte check](visual-drive-02-policy-replay-bytes.json) |
| Visual on RTX 3090 | [All 6,984 decisions](replication-audit.json) | [Same runtime, exact match](replication-replay.json) |
| Frozen Spielberg | [All three attempts](spielberg-audit.json) | [Same runtime, exact match](spielberg-drive-01-policy-replay.json) and [byte check](spielberg-drive-01-policy-replay-bytes.json) |

The RISE visual replay matched every saved action and internal state value. That evaluator predates the runtime manifest. We label this replay diagnostic because we cannot establish exact runtime identity. The game audit independently checked 139,680 physics ticks, all 6,985 policy images and video frames, sector times and the finish event. MP4 compression is lossy. Only retained lossless snapshots can prove the full-resolution source bytes for those frames.

[Set up the game](../../docs/RUN_GAME.md) · [Train the visual actor](../../docs/VISUAL_ACTOR.md) · [Run the frozen test](../../docs/HELDOUT_EVALUATION.txt) · [Audit an evaluation](../../scripts/evidence/README.md)

The public evidence contains code, videos, measurements and hashes. The data collection commands generate fresh episodes. Exact training archives, weights, per-frame records and prediction arrays remain local. Public readers can check the videos and reported identities. Replaying these exact policy outputs requires the retained files.
