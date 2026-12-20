# RISE Short time trial

How much faster can a learned driver take the built-in LC26 through RISE Motordrome Short? The [camera driver](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/dreamer-55.mp4) reached **2:16.254** after a change to its training targets. The [track-specific motion driver](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/motion-04.mp4) reached **1:32.820**. They use different information and answer different questions.

Watch [old and new Dreamer](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/compare-dreamer.mp4) or [old Dreamer and Motion 04](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/compare.mp4) side by side. Both excerpts play at simulation speed for 28 seconds. Each starts on the first recorded frame after the timing line. The offset is less than 40 ms. The full videos include the approach to the line. The upper clock counts from reset. The lower clock measures the lap. The displayed result is the final game time.

## Full recordings

Click a driver for its complete lap. The three sectors are successive parts of the circuit. Their times sum to the game lap. Peak speed is the largest recorded speed between line crossings.

| Driver | Lap | Sector 1 (s) | Sector 2 (s) | Sector 3 (s) | Peak (km/h) | Evidence |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [Original Dreamer on RTX 3090](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.2.0/rise-replication-annotated.mp4) | 4:28.162 | 70.328 | 105.322 | 92.512 | 73.2 | [Profile](baseline-gpu.json) |
| [Dreamer 35](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/dreamer-35.mp4) | 2:54.250 | 46.732 | 66.998 | 60.520 | 127.3 | [Audit](dreamer-35-audit.json) · [Profile](dreamer-35-profile.json) |
| [Dreamer 55](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/dreamer-55.mp4) | 2:16.254 | 36.230 | 50.056 | 49.968 | 195.0 | [Audit](dreamer-55-audit.json) · [Profile](dreamer-55-profile.json) |
| [Motion 01](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/motion-01.mp4) | 1:34.098 | 24.212 | 35.516 | 34.370 | 299.5 | [Audit](race01-audit.json) |
| [Motion 02](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/motion-02.mp4) | 1:33.148 | 23.848 | 35.358 | 33.942 | 299.5 | [Audit](race02-audit.json) |
| [Motion 03](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/motion-03.mp4) | 1:32.824 | 23.848 | 35.356 | 33.620 | 299.5 | [Audit](race03-audit.json) |
| [Motion 04](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/motion-04.mp4) | **1:32.820** | 23.848 | 35.320 | 33.652 | 299.5 | [Audit](race04-audit.json) · [Profile](motion-04-profile.json) |
| [Filtered V2 leader](https://librecorsa.org/api/laps?track=rwanda_official_short&vehicle=lc26&physics=538&limit=1&assists=semi_pro&realism=full&surface=dry) | 1:25.688 | 21.376 | 33.608 | 30.704 | 325.5 | [Profile](board-profile.json) |

[Unannotated Dreamer 55 camera](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/lc26-dreamer-55.mp4) · [Unannotated Motion 04 camera](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/lc26-motion-04.mp4) · [All recordings and checksums](videos.json)

The six new recordings use the original [pinned game](https://github.com/sabdulmajid/librecorsa/tree/910669354127b71c3905c8cae0d31aefb695532a), its 5,340 m training circuit, TV pod camera, dry surface, soft tyres, full realism, semi-pro aids, 35 kg starting fuel, automatic gears and automatic clutch. The car starts at 5 m/s about 200 m before the line. The game accepts one external steering and pedal command per 20 physics ticks. It advances 2 ms per tick. The game teacher and autopilot stay off. All six completed one valid lap with zero recorded wall contact and zero time off track. Each candidate got one fixed-start browser test. No new circuit was tested.

## What improved in Dreamer?

The previous actor had learned to cruise near 72 km/h. Repeating the old training would keep rewarding that speed. The [new camera and control training](../../docs/VISUAL_PACE.md) uses targets that vary with the upcoming curve, braking distance and exit. The labels 35 and 55 identify maximum training targets in metres per second. They are not limits on the simulator. Actual speed can exceed a target. The two candidates also differ in training duration and other settings.

The faster visual lap took **131.908 seconds less (49.19%)** than the earlier GPU lap. Watch 00:34–00:42 in the Dreamer 55 recording. On the approach to the Link Hairpin it reached 140.8 km/h. It slowed to 47.9 km/h, turned left and accelerated past 90 km/h on exit. The fraction of timed physics ticks with at least 5% braking rose from 0.19% to 8.29% in Dreamer 35 and 16.65% in Dreamer 55. These fractions measure use of the brake. A higher fraction need not mean better braking.

We checked the model response separately. We held the image and recurrent state fixed, then compared each decision with speed adjusted by ±2 m/s. The 55 actor requested less throttle or more brake in 100% of pairs at higher speed. In another check, an increase in rightward yaw reduced right steering in 100% of pairs. Yaw rate measures how quickly the car rotates. Compare [the earlier actor](old-feedback.json), [35](dreamer-35-feedback.json) and [55](dreamer-55-feedback.json). The checks use different recorded states for each actor. They test responses to a sensor change. They cannot measure recovery over a full alternative lap.

The recurrent world model stayed fixed at 1,003 updates. The control network and camera estimator changed through supervised learning. None of the new results isolate the contribution of the recurrent state. There was no online policy update, future search or new reinforcement learning during these drives.

| Candidate | Training and evaluations | Image error for Dreamer | Repeat the last image |
| --- | --- | ---: | ---: |
| [Watch Dreamer 35](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/futures-35.mp4) | [Fit](training-check-35.json) · [Results](dreamer-35-results.json) · [Exact replay](dreamer-35-policy-replay-audit.json) | 34.43 | 16.14 |
| [Watch Dreamer 55](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/futures-55.mp4) | [Fit](training-check-55.json) · [Results](dreamer-55-results.json) · [Exact replay](dreamer-55-policy-replay-audit.json) | 34.98 | 16.24 |

The videos each show six windows at half speed. In each window, the decoder predicts 32 frames (1.28 s) from past images and the recorded future commands. Lower mean absolute RGB error is better on the 0–255 scale. Repeating the last image still won. The same step indices cover different locations at different speeds. These recordings do not show improved prediction quality.

We fitted the models locally with 44,202 examples from the same seven RISE demonstrations. The fitting records identify both scripts by hash because the training checkout had local changes. GPU jobs 808327 and 808329 used one RTX 3090 on WATcloud, policy seed 1, [clean evaluation source](https://github.com/sabdulmajid/dreamer-corsa/tree/077342825d27c5825351aa0ea36586280dfc4c44) and the trained mean action. The separate GPU replays reproduced every command exactly. The CPU sensor checks allow small numerical differences.

## What got the second driver close to the leaderboard?

Motion 04 uses a **track-specific fit** of steering, pedal, speed and turn rate against estimated distance. It integrates speed to estimate distance. It corrects errors with feedback from speed and yaw rate. The training driver used road geometry. The deployed model has one fitted point per training action, so it can memorize a lap. It receives no camera, game position, future trajectory or clock. It has no Dreamer weights.

The [search](search.jsonl) ran with LibreCorsa physics in Node. Of [51 reference attempts](summary.json), 40 finished. Of 228 fitted trials, 38 finished, 189 left the road and one reversed. Four selected fits ran in the full browser on a Mac with seed 0 and [this driving code](https://github.com/sabdulmajid/dreamer-corsa/tree/6dde6f92e364971947bdbd18ef1bdba4bff6ce0a/scripts/pace). The release adds the per-section training settings used for the final fits. We reproduced all 9,949 commands from their permitted motion inputs. In a [separate physics test](feedback-screen.json), all four left the track when we removed feedback. Their browser results measure selected performance on familiar geometry.

At **00:24.28** of [Motion 04](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/motion-04.mp4), the car braked for the Link Hairpin. It slowed from 234.3 to 60.2 km/h over 87.5 m of track progress. Its peak over the whole lap was 299.5 km/h. All four motion runs peaked at essentially the same speed. The first to last gain was 1.278 s. The last two differed by only 4 ms, or two physics ticks. This is too small to establish reliable superiority. Starting speeds, lines, braking and exit speeds all affect lap time.

[![Motion 04 slows from 234 km/h for the Link Hairpin](hairpin.gif)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/motion-04.mp4)

## How close is 1:32.820?

The [20 December 2026 board snapshot](boards.json) uses the [official V2 results](https://librecorsa.org/api/laps?track=rwanda_official_short&vehicle=lc26&physics=538&limit=1&assists=semi_pro&realism=full&surface=dry) for LC26, RISE Short, physics 538, full realism, semi-pro and dry conditions. [LibreCorsa separates versions](https://docs.librecorsa.org/playing/online/#physics-and-circuit-version-updates). The V3 time of 1:25.076 uses revision 539. We excluded it.

Of [3,892 driver bests](board-window.json), 130 were faster than Motion 04, one tied it and 3,761 were slower. The 10% threshold was 1:35.112. The median was 1:42.696. The visual driver still trails that median. No time was submitted. The recorded leader finished **7.132 seconds faster**. Motion 04 took **8.32% more time**.

| Where Motion 04 lost time | Estimated extra seconds | Sampling bracket (s) |
| --- | ---: | ---: |
| T3 Link Hairpin to T4 West Hill Hairpin | 1.197 | 1.116–1.308 |
| T11 to T12 in the Kidogo Esses | 1.006 | 0.912–1.104 |
| T2 The Bowl to T3 Link Hairpin | 0.874 | 0.800–1.000 |

These intervals account for about 43% of the total gap. [All crossings](gap.json) use linear interpolation at approximate turn markers. The brackets use adjacent sample times. They do not cover other sources of error. The intervals include all road between markers. Sector losses measured by the game were 2.472, 1.712 and 2.948 s. These are two ways of dividing the same gap.

The leader crossed the start at about 274.1 km/h. Motion 04 crossed at 234.2 km/h. The leader's fuel load was unavailable. Setup, approach and control options can differ. The public recording passed the game validator. Its samples are 40–60 ms apart. Our speed samples are 40 ms apart. A public entry cannot prove who supplied the inputs. A sampled peak does not establish maximum vehicle speed. Neither time establishes a global optimum.

## Reproduce and improve

[Fit and drive the models](../../docs/RISE_PACE.md) · [Camera training](../../docs/VISUAL_PACE.md) · [WATcloud setup](../../scripts/compute/README.md)

The [four high-speed runs](high-speed-data.json) now provide 9,949 additional image and command pairs. They were kept separate from this visual training. On Motion 04, [93% of timed decisions](future-data.json) were above the highest speed in the original seven demonstrations. We need varied entries and recoveries at these speeds before testing reliability on a new circuit. Measure completion first, then median clean lap time and best time across repeated starts.

To check the published records offline, run `python3.11 scripts/pace/verify_release.py`. Add the folder of downloaded MP4s to check every video byte against its SHA256. The exact weights, per-frame logs, training arrays and uncompressed snapshots remain local. Replaying all inference and checking every observation requires those files. The video integrity checks compare decoded pixels with tolerances for compression. Only retained source PNGs can establish exact full-resolution pixels.
