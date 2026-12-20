# Where does a faster driver lose control?

**Pace D finished RISE Short in 1:48.464.** It saved 21.890 seconds over the previous camera driver on the same WATcloud setup. The initial winner, Pace A, finished in 1:51.480. Two faster approaches ended off the road at the South Hairpin. The difference is visible in [nine seconds of side-by-side game footage](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/corner.mp4).

[Fastest lap with instruments](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/pace-d.mp4) · [Pace A](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/fastest.mp4) · [First 40 seconds against v0.4](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/compare.mp4) · [Future frames](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/futures-d.mp4) · [Generated circuits](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/generated-a.mp4) · [Files and checksums](videos.json)

## What counts as a result?

We fixed [three training profiles](plan.json) in [commit 26b7750](https://github.com/sabdulmajid/dreamer-corsa/commit/26b7750) before testing. The selection rule accepts the lowest game time among valid laps. We kept each failure. All three drivers had one fixed start. A later fit, D, used the failures to change training. Its result stays separate.

| Driver | S1 | S2 | S3 | Lap or stop | Peak | Average |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| [v0.4](../distill/rise-profile.json) | 34.238 | 47.210 | 48.906 | 2:10.354 | 232.7 | 147.48 |
| [Pace A](a/compact.json) | 29.142 | 40.486 | 41.852 | **1:51.480** | **271.1** | **172.44** |
| [Pace B](b/compact.json) | 26.868 | — | — | Off track near T7 | 284.0 | — |
| [Pace C](c/compact.json) | 26.272 | — | — | Off track near T7 | 285.0 | — |
| [D, follow-up](d/compact.json) | 28.406 | 39.410 | 40.648 | **1:48.464** | **284.9** | **177.24** |
| [Public V2 leader](leader.json) | 21.376 | 33.608 | 30.704 | 1:25.688 | 325.5 | 224.35 |

Sectors use seconds. Speeds use km/h. The game times the 5,340 m lap from the flying start. Average speed divides this nominal length by the lap time. Peaks use 25 Hz samples on timed laps and the entire attempt on failed runs. Public replay samples are less frequent. B and C spent 0.410 and 0.430 seconds off track. Neither hit a wall.

**Original game videos** · [A](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/rise-a.mp4) · [B](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/rise-b.mp4) · [C](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/rise-c.mp4) · [Exploratory D](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/rise-d.mp4)

### One follow-up after the departures

[Profile D](followup.json) retains a 99.4% target on unconstrained sections. It increases the training margin to 11 m and assumes 14 m/s² of braking. These changes move braking earlier across the circuit. No location-specific patch runs in the car.

D finished 3.016 seconds ahead of A. It saved another 0.736, 1.076 and 1.204 seconds across the three sectors. Its [largest losses to the public lap](d/splits.json) were T2–T3 (2.855 s), T3–T4 (2.653 s) and T1–T2 (2.393 s). These three intervals account for 7.901 seconds of the 22.776-second gap. D crossed the line at 232.3 km/h at the start of its timed lap. It gained time against v0.4 in every interval and remained 15.644 seconds behind the Motion 04 teacher.

[Watch D](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/pace-d.mp4) at video time **42.32 s** for its peak. At **46.08–49.08 s**, it slowed from 256.9 to 97.9 km/h before the West Hill Hairpin. The film includes the approach to the line. The game time excludes it.

### Where did the time go?

Pace A cut 5.096, 6.724 and 7.054 seconds from sectors 1 to 3. Its largest gains over v0.4 were T3–T4 (2.705 s), T2–T3 (2.223 s) and T5–T6 (2.058 s). It gained time in all 15 intervals.

The [14 turn crossings and two timing lines](splits.json) also show where to work next. The gaps to the public leader from T1 to T2, T2 to T3 and T3 to T4 total **9.075 seconds**, about 35% of the gap. The leader was already travelling at 274.1 km/h at the line. A crossed at 224.5 km/h. These times include the road between markers. The [calculation](../../scripts/limit/splits.py) interpolates between position samples. An approximate turn marker can differ from the apex.

| Share of timed lap | v0.4 | Pace A | Pace D | Public leader |
| --- | ---: | ---: | ---: | ---: |
| Throttle at least 95% | 7.58% | 24.04% | 34.10% | 80.03% |
| Brake at least 5% | 17.06% | 16.25% | 17.55% | 7.53% |

The local shares use applied inputs every 2 ms. The board estimate holds each recorded input to the next replay sample. The difference warrants a closer look at corner exits and confidence on straights. Increasing throttle everywhere already proved risky.

### What happened at Turns 6 and 7?

The [comparison](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/corner.mp4) starts at the first camera frame after 3,050 m in each run. Both views play at simulator speed. C holds its final frame for two seconds. The table uses the first sample at or past each marker. Readings at the same distance can come from different moments in the video.

| Driver | T6 speed | Speed near 3,400 m | Throttle there | Center margin at T7 |
| --- | ---: | ---: | ---: | ---: |
| A | 134.9 km/h | 104.2 km/h | 1.7% | +5.19 m |
| B | 149.7 km/h | 127.4 km/h | 94.9% | −0.74 m |
| C | 149.7 km/h | 119.6 km/h | 99.7% | −0.54 m |

The margin equals half the road width minus the absolute lateral offset of the car center. A negative margin puts the center outside the road. The [game validity check](a/audit.json) also accounts for contact and time off the road. The [samples](corner.json) show both failed drivers accelerating near the second turn. The cars followed different lines. These observations alone cannot tell us which single change would prevent the departures.

## How did the driver learn?

1. **Collect.** The [Motion 04 teacher](../../docs/RISE_PACE.md) reached 1:32.820 and 299.5 km/h. It relies on a control sequence fitted to RISE. We used three fast runs, Motion 02–04, with 7,439 transitions. Four reference and recovery sets contributed 44,202 more examples. We reserved Motion 01 for forecasting. These are all RISE recordings.
2. **Set training targets.** For each metre along RISE, compute the median teacher speed. Multiply by a fraction. Apply a limit from road curvature, then work backward for braking and forward for acceleration. The farther the braking margin extends, the sooner a speed target can fall. Motion commands teach steering. Recovery examples teach how to return toward the road center. The [camera fit](../../scripts/distill/fit_camera.py) learns from those labels.
3. **Train the actor.** The actor chooses steering and a signed pedal. A positive pedal requests throttle and a negative pedal requests braking. In each batch of 256, 16 examples use recorded motion commands. Another 240 teach corrections for errors in speed and turning. We vary speed and yaw rate on 180 of those examples. Only real observations and actions enter Dreamer's recorded history. Each [actor fit](../../scripts/distill/fit_actor.py) uses 9,500 updates after 11,500 camera updates. The v0.4 counts were 8,500 and 9,500 respectively.
4. **Keep the comparison fair.** Each model starts from the same DreamerV3 world after 1,003 earlier updates and 156 RISE dynamics updates. The comparison changes the camera and actor together. It does not isolate one parameter. The [training audit](training.json) verifies unchanged world parameters. The [follow-up audit](d-training.json) checks D. No policy learns during a timed lap.

| Training parameter | v0.4 | A | B | C | D |
| --- | ---: | ---: | ---: | ---: | ---: |
| Teacher speed fraction | 84% | 94.6% | 99.5% | 100% | 99.4% |
| Training ceiling (m/s) | 66 | 81 | 85 | 85 | 85 |
| Lateral acceleration (m/s²) | 14 | 20 | 26 | 33 | 21.5 |
| Braking (m/s²) | 9.5 | 14.5 | 18 | 23 | 14 |
| Margin (m) | 14 | 9 | 6 | 4 | 11 |

The highest actual speed labels for A, B, C and D were 281.8, 297.6, 299.5 and 296.1 km/h. A ceiling on training labels does not cap the car during evaluation.

### Inputs and possible memorization

The car runs in LibreCorsa's original browser `DriveSession`. The pinned LC26, original RISE mesh, WebGL camera and game timer remain active. Each control lasts 20 physics ticks of 2 ms. The network receives 25 observations per second. Each includes the resized 64 × 64 RGB image, speed, yaw rate and episode flags. Dreamer's recurrent state carries information from earlier images and actions. A direct camera branch also reads the 64 × 24 road band.

Track ID, world position, distance, timer, map, route commands, targets and teacher inputs stay outside the actor. The simulator still uses road geometry for physics and scoring. A network can recognize landmarks or infer its place from previous actions. RISE is a training circuit. This setup cannot exclude implicit memorization.

### Which inputs changed decisions?

A [local check](local/local.json) ran Pace A on a Mac CPU with seed 2. It finished cleanly in 1:51.474, 0.006 s from the GPU time. This check used a different device and seed. It has [exact action replay](local/replay.json) and game trace checks but lacks the cluster's source archive verification. It is excluded from model selection.

On this recording, the [motion test](local/feedback.json) held the image and memory fixed. It compared a speed reading 2 m/s higher with one 2 m/s lower. The higher reading reduced the signed pedal in 99.39% of 2,940 comparisons. Increasing rightward yaw reduced rightward steering in all comparisons. In a separate [camera test](local/probe.json), replacing the direct road crop with its average color changed steering by 0.122 on average. Swapping Dreamer's state with another state from half a recording away changed it by 0.0036. Steering ranges from −1 to +1. These observations suggest a strong reliance on direct vision. They do not measure the benefit of memory across a full drive.

Both local tests first reproduced controls within 0.000003. A different [batched sensitivity test](../../scripts/limit/gpu_probe.py) exceeded the preset 0.01 tolerance for the recorded GPU controls. Peak pedal differences were 0.01084 on A and 0.01137 on D. CPU batch checks of the GPU recordings also exceeded tolerance. We discarded those sensitivity estimates. Exact replay one observation at a time passed on all four WATcloud recordings. We have no accepted input sensitivity estimate for D.

### How fast can the LC26 go?

I measured the original LC26 physics on an independent 6 km straight. The test holds full throttle, uses small centering corrections and starts at 18 km/h. No driver or lap time enters this test. At 1,328 m, changing only the availability of low drag raised the peak from [316.264](straight-rise.json) to [345.776 km/h](straight-rise-x.json). The [research bridge](https://github.com/sabdulmajid/librecorsa/blob/910669354127b71c3905c8cae0d31aefb695532a/src/lib/drive-session.ts#L3854-L3860) disables the wing and overtake buttons. The upper figure is outside this driver's controls.

The low-drag experiment initially used the default detection gate. I corrected the fixture to use the same [overtaking rules as the game](https://github.com/sabdulmajid/librecorsa/blob/910669354127b71c3905c8cae0d31aefb695532a/src/lib/drive-session.ts#L1261-L1264) and reran all four conditions. The normal-wing results stayed the same. [All four runs and commands](../../docs/VARIANTS.md#isolate-a-top-speed-measurement) include the temporary peak and speed after the battery reaches its lower limit. With normal wings at RISE altitude, the peak occurred after 815 m in eighth gear at 11,198 rpm. By 6 km, the [energy store](https://github.com/sabdulmajid/librecorsa/blob/910669354127b71c3905c8cae0d31aefb695532a/src/lib/sim/f12026-car/ers-2026.ts) had fallen from 4,000 to 20 kJ. Speed fell to 252.5 km/h with full throttle still requested.

The [public leaderboard](https://librecorsa.org/api/laps?track=rwanda_official_short&vehicle=lc26&physics=538&limit=1&assists=semi_pro&realism=full&surface=dry) matches car, circuit, physics 538, semi-pro assists, full realism and dry surface. The saved leader set its time on 26 November 2026 UTC. Setup, fuel, wing use, approach and battery history may differ. A single best public lap, a teacher lap and a temporary straight-line peak cannot establish an absolute speed limit or optimal lap. We submitted no research lap to the board.

## Did new training roads help Dreamer?

A world model predicts what the car will see and how it will move after a command. The actor chooses the command. Two separate experiments changed the forecast model. Neither model controlled the recorded laps.

![Two generated courses on the same scale with measured reference braking](circuits.png)

The [track generator](../../docs/VARIANTS.md) changes straight lengths, turn angles, radii and chicanes. It builds road geometry, barriers, collision surfaces and timing data together. Each seed defines one parent. Variants and mirrors stay with their parent. Four-, five- and six-sided parents supply training geometry. Seven-sided parents are reserved for validation and eight-sided parents for testing. The two courses here both belong to training. No new test circuit was opened. Both roads are flat and sparse compared with RISE.

| Generated course | Reference | v0.4 distance after line | A distance after line | A peak |
| --- | --- | ---: | ---: | ---: |
| [Seed 0](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/arc0-reference.mp4) | 2,983 transitions | 271.7 m | 275.5 m | 183.4 km/h |
| [Seed 1, mirrored](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/arc1-reference.mp4) | 2,380 transitions | 197.3 m | 191.4 m | 184.8 km/h |

A route-aware reference completed both, yielding **5,363 additional transitions**. A transition connects an observation and command to the next observation. The [previous student](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/generated.mp4) and [Pace A](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/generated-a.mp4) each collided on both. We ran these after the student weights were fixed. We verified all 631 and 549 applied commands respectively. On the mirrored course Pace A first exceeded 5% braking one 2 ms tick after the first observation with accumulated time off the road. The [exploratory D run](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/generated-d.mp4) also collided on both. It covered 272.238 m and 192.932 m after the line, with peaks of 188.16 and 194.09 km/h. All 534 commands passed replay. The [braking check](../../docs/VARIANTS.md) found just 40 ms above 5% braking in complete on-road samples on the mirrored layout. These are development tests. The [earlier official venue study](../distill/README.md) remains separate.

### Experiment 1 — train the world itself

The [matched experiment](../../scripts/limit/adapt.py) trained two copies of the same world. Each copy got two passes through 114 non-overlapping blocks of 64 observations. Both received 152 updates with three sequences of 32 steps per batch. The encoder, recurrent dynamics and decoder changed. The actor stayed outside the experiment. One fit used only RISE Motion 02–04. The other replaced 46 randomly selected blocks with the complete blocks available on seed 0. All replaced blocks came from the training partition. The original world already had extensive RISE exposure.

Each forecast starts with 32 observations. It then uses the next 32 recorded commands and receives no new images, speeds or turn rates for 1.28 seconds. Each number below is a mean absolute error. The mean combines all windows, all predicted steps and three random draws of the model state. Repeating the last measurement supplies a simple baseline. All three evaluation recordings were excluded from these updates.

| Speed error, km/h ↓ | Windows | Original | RISE only | Mixed | Hold last speed |
| --- | ---: | ---: | ---: | ---: | ---: |
| RISE Motion 01 | 39 | 51.08 | 46.43 | 60.27 | 15.22 |
| RISE Pace A | 45 | 47.03 | 44.85 | 50.02 | 14.68 |
| Generated seed 1 | 37 | 105.97 | 93.98 | 44.62 | 1.26 |

The mixed model cut error on generated seed 1 by 49.37 km/h versus equally many RISE-only updates. It lost accuracy on both RISE recordings. The generated reference held close to 90 km/h, which makes the last speed a strong predictor. The mixed model also reduced image error there from 34.25 to 30.22 on a 0–255 scale. Repeating the last frame gave 4.25. [Full measurements and model hashes](adapt.json)

The [Pace A forecast video](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/futures.mp4) shows the **original onboard world** in six shorter excerpts. The orange section starts after observation ends. Mean pixel error was 38.49 versus 16.77 for the last observed frame. These windows and model states differ from the 45 independent windows above. The [same comparison for D](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/futures-d.mp4) gave 36.97 versus 17.99. The images remain blurry. Better lap times do not prove better imagination.

### Experiment 2 — predict changes in motion

A separate [small regression model](../../scripts/limit/motion.py) estimates changes in speed and yaw rate. It uses recent motion, consecutive commands and the imagined recurrent state. At test time it feeds its own predictions into the next step. The recorded future commands are known. This is useful for testing dynamics under a given command sequence. It cannot predict which commands an independent driver would choose.

| Speed error, km/h ↓ | Hold last | Motion and commands | Add Dreamer features |
| --- | ---: | ---: | ---: |
| Excluded Motion 01 | 15.22 | 3.86 | 3.79 |
| Previous v0.4 lap | 10.78 | 7.76 | 7.79 |

Most of the benefit came from motion and commands. [Full comparison](motion.json)

With the same 114-window budget, [replacing 46 blocks with seed 0](expanded.json) cut this model's speed error on seed 1 from 8.07 to 2.59 km/h. Yaw rate error fell from 0.205 to 0.031 rad/s. Holding the last yaw rate gave 0.053 rad/s. Keeping all 160 blocks yielded 3.06 km/h and 0.043 rad/s. More data did not win every comparison. A simpler model without Dreamer features gave similar results. These tests support more varied data collection, with no evidence yet of a clean new-circuit lap.

## What size should the camera be?

The [camera comparison](../resolution/README.md) used 12 offline fits with four resolutions and three initialization seeds. At 64 × 64, mean target-speed error increased from 10.83 km/h on familiar sections to 31.99 on a reserved 1.4 km section. At 96 × 96, bearing error was 0.11° lower. At 128 × 128, turn direction was 2.2 percentage points more accurate. Neither size improved speed estimation. The 128-pixel input carries four times as many bytes. We kept 64 × 64. Only 64 ran the full driver. These results do not identify the fastest possible resolution.

## Check or repeat the study

From the repository root with Python 3.11 or newer, run the following commands. Only the second command needs the release videos. Put them all in one directory.

```sh
python3 scripts/limit/verify.py
python3 scripts/limit/verify.py path/to/downloaded/videos
python3 scripts/resolution/report.py
```

The verifier checks the training profiles, source hashes, model identities, audited trace and replay references, ticks, times and movie checksums. The original private recordings were checked separately. The public verifier cannot rerun the policy from a compressed movie. Checkpoints, raw state logs and per-step training samples stay outside Git.

- **Make a new run.** Follow the [training guide](../../scripts/distill/fit.md) with `--pace a`, `b`, `c` or `d`. Use a new output directory for each recording. The [GPU instructions](../../scripts/compute/README.md) cover headless Chrome on a compute node. A new fit has its own model identity and results.
- **Make a new road.** Follow the [generator guide](../../docs/VARIANTS.md). It includes the one-second check, a complete reference drive, array loading, frame alignment and collision checks. Keep a development parent separate from an untouched test family.
- **Check private records.** The following commands require the original verified inputs. Set the paths to the adapted world, fast lap export, both reference captures, and A's episode folder. Use trusted checkpoints only. Each output directory must be new. The adaptation command also accepts `--smoke`.

```sh
export PYTHONPATH=python:.
python scripts/limit/splits.py "$PACE_A"
python scripts/limit/motion.py --world "$WORLD" --motion "$FAST" --out runs/readout
python scripts/limit/expand.py --world "$WORLD" --motion "$FAST" \
  --extra "$ARC0" --development "$ARC1" --out runs/expanded
python scripts/limit/adapt.py --world "$WORLD" --motion "$FAST" \
  --extra "$ARC0" --development "$ARC1" --pace "$PACE_A" --out runs/adaptation
```

The [registered plan](plan.json) and [fitted model identities](training.json) record sources for this comparison. The local training checkout included concurrent work. The audit rechecked all four fitting script hashes. The WATcloud drives used the same clean evaluation snapshot as v0.4. Each ran the built-in LC26 on a shared RTX 3090 with seed 1 and a 5 m/s start. The actor used the mean action. GPU replay repeated the recorded observations and verified exact action outputs. This check does not repeat the physics run. We separately checked the game clock, original assets, control ticks and video frames.

**Next test.** Collect more varied corner entries and recovery examples at racing speeds. Hold out entire course families. Rank candidates by clean finish rate first, then median valid lap time across repeated starts. Lock the winning model before opening a fresh test venue. Every failed attempt belongs in the result.
