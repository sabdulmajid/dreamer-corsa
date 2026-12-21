# Inside the LC26

**[RISE Short · 1:45.766 on the RTX 3090](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.8.1/rise-1.12-gpu.mp4)** · [Same setting, off track on the Mac](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.8.0/rise-1.12.mp4) · [Turn 13 comparison](../speed8/README.md#did-the-car-just-brake-too-late)

**[RISE Short · 1:46.518](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.8.0/rise-1.08.mp4)** · [Speed comparisons](../speed8/README.md) · **[North Loop · 1:29.150](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.8.0/north-loop-faster.mp4)** · [Four faster laps](../matrix8/pace/README.md)

These [v0.8 films](https://github.com/sabdulmajid/dreamer-corsa/releases/tag/v0.8.0) show different camera methods. Both include the approach, the full timed lap and sound from a replay of the recorded controls. The [third recording](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.8.0/rise-1.12.mp4) shows a failed 1.12 attempt after Turn 13. The car leaves the road near 1:39.

[![West Hill Hairpin in the 1:47.380 run. Select for the full recording.](../../docs/media/record-lap.gif)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/higher-target.mp4)

**[Previous RISE lap · 1:47.380](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/higher-target.mp4)** · [v0.7 study](../speed/README.md) · [Two new circuits](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/new-roads.mp4) · [All four test drives](../transfer/README.md#test-results)

All MP4s in [v0.7](https://github.com/sabdulmajid/dreamer-corsa/releases/tag/v0.7.0) and [v0.6](https://github.com/sabdulmajid/dreamer-corsa/releases/tag/v0.6.0) include reconstructed engine sound. [Sprint and Higher Target](../../scripts/showcase/AUDIO.md#approximate-replay-in-v07) used an approximate sound replay. The speed discrepancies stayed below 0.0042 and 0.00008 km/h respectively. Video, timing and recorded actions are unchanged.

<details>
<summary>Play the 24 films from v0.6 and v0.7 offline with chapter controls (1.23 GB)</summary>

From a local clone, use GitHub CLI and Python 3.11 or newer. The project’s [player](../../scripts/showcase/player.html) opens as a local file and needs no server.

```sh
mkdir -p runs/lc26-films
cp scripts/showcase/player.html runs/lc26-films/index.html
gh release download v0.6.0 --repo sabdulmajid/dreamer-corsa --pattern '*.mp4' --dir runs/lc26-showcase
gh release download v0.7.0 --repo sabdulmajid/dreamer-corsa --pattern '*.mp4' --dir runs/lc26-experiments
python3 scripts/showcase/verify.py runs/lc26-showcase
python3 scripts/showcase/results.py runs/lc26-experiments
```

Open `runs/lc26-films/index.html` in Chrome. The player reads the two adjacent film folders. Keep both names unchanged.

</details>

## First speed study and highlights

[Play the highlights MP4](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/highlights.mp4) · [16 films from the first study](https://github.com/sabdulmajid/dreamer-corsa/releases/tag/v0.6.0) · [Project overview](../../README.md)

**At 0:00**, Early Brake reaches 284.9 km/h and brakes for the West Hill Hairpin. **At 0:11**, compare two different ways to take Turn 7. **At 0:20**, watch Dreamer predict the next 1.28 seconds. **At 0:30**, see what happens when the scenery changes. The [edit list](highlights.json) gives the exact source frames. Only the full runs below can establish a lap time.

## RISE Short

RISE Motordrome’s short circuit measures 5,340 m. The game measures the flying lap from one timing line crossing to the next. The films start before the first crossing. Each new driver had one GPU attempt in this comparison under the [same control and timing rules](../limit/README.md). A failed run has no lap time.

| Camera driver | What changed in training | Game time | Peak km/h | Continuous game view |
| --- | --- | ---: | ---: | --- |
| **[Early Brake](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/early-brake.mp4)** | Kept fast straight targets with an 11 m braking margin | **1:48.464** | 284.9 | [Onboard](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/onboard-early-brake.mp4) |
| [Balanced](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/balanced.mp4) | Raised target speed with a 9 m margin | 1:51.480 | 271.1 | [Onboard](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/onboard-balanced.mp4) |
| Late Brake | Used a 6 m margin and stronger assumed braking | Off at Turn 7 | 284.0 | [Onboard](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/onboard-late-brake.mp4) |
| Attack | Used the full teacher target with a 4 m margin | Off at Turn 7 | 285.0 | [Onboard](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/onboard-attack.mp4) |
| Original | Earlier camera driver with lower speed targets | 2:10.354 | 232.7 | [First 40 s vs. Balanced](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/comparison.mp4) |

In the archived files, Early Brake is [D](../limit/followup.json). Balanced, Late Brake and Attack are [A, B and C](../limit/plan.json). Original is [v0.4](../distill/README.md). Balanced won the planned comparison. Early Brake used lessons from the failures. Its 21.890 s improvement over Original is a development result. The [teacher](../pace/README.md) finished in 1:32.820. The [public replay](../limit/leader.json) recorded 1:25.688 with different controls available.

### Two cars at the South Hairpin

[Play the comparison](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/turn-seven.mp4). Both videos start at the same approach marker. They run at normal speed. Compare the first 25 Hz reading at each marker, since the cars reach each one at different times.

| [Recorded measurement](../limit/corner.json) | Balanced | Attack |
| --- | ---: | ---: |
| Speed near 3,381 m | 134.9 km/h | 149.7 km/h |
| Throttle near 3,400 m | 1.7% | 99.7% |
| Margin from car center to road edge near 3,427 m | +5.185 m | −0.544 m |

At **6.60 s** the first sampled departure appears on the right. Attack had already applied almost full throttle between bends. It ran wide. The negative margin means its center crossed the edge. Different steering and positions also affected the outcome. Both failed runs ended off track without a wall impact.

## Training data

All 10 training recordings came from the built-in LC26 on RISE Short. Each example pairs an observation with a control. Consecutive examples are closely related.

| [Reference recordings](../actual-game-v2/datasets.json) and [fast laps](../pace/high-speed-data.json) | Runs | Examples |
| --- | ---: | ---: |
| Clean reference laps | 2 | 11,624 |
| Steering disturbances and recovery | 2 | 11,624 |
| Centerline following | 1 | 6,982 |
| Lateral offsets and recovery | 2 | 13,972 |
| Circuit-fitted teacher, Motion 02–04 | 3 | 7,439 |
| **Total used for camera training** | **10** | **51,641** |

1. **Predict motion.** Starting from 1,003 Dreamer updates, we fine-tuned the encoder, recurrent dynamics and decoder for 156 supervised updates on Motion 02–04. Motion 01 was held out for prediction tests on this same course.
2. **Read the road.** Early Brake used 11,500 updates on a 64 × 24 crop of the 64 × 64 camera image. During training, we used track geometry and the teacher’s speed profile to label bends and target speed. The driver estimates both from pixels during evaluation.
3. **Choose controls.** We trained the actor and camera projection for 9,500 updates with the world model fixed. Each batch used 16 teacher commands and 240 feedback targets. We changed speed and turn rate on 180 of the feedback examples. This is [supervised distillation](../../scripts/distill/fit.md). There was no lap-time reward optimization in this stage.
4. **Check predictions separately.** Compare [Early Brake](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/forecast.mp4) and [Balanced](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/balanced-forecast.mp4) at half speed. Each window supplies 32 observed frames and then 32 known commands. The decoder predicts future frames without seeing them. On [Early Brake’s six windows](../limit/d/futures-d.json), the mean absolute pixel error was 36.97 on a 0–255 scale. Repeating the last frame scored 17.99. Lower is better. A clean lap can coexist with weak forecasts.

## Two development roads

[Arc Park](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/arc-park-reference.mp4) is generated seed 0. [Switchback](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/switchback-reference.mp4) is mirrored seed 1. These are project names. The links show a route-aware reference driver. Its 2,983 and 2,380 transitions are separate from the RISE dataset above.

[Early Brake](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/training-roads.mp4), [Balanced](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/balanced-training-roads.mp4) and [Original](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/original-training-roads.mp4) all hit walls on both roads. Early Brake covered 272.2 m and 192.9 m after the timing line. See [road generation and checks](../../docs/VARIANTS.md) and [the separate prediction experiments](../limit/README.md).

## Verification

The [original silent recordings](../limit/videos.json) remain available. We updated display names on seven films. The [v0.6 manifest](videos.json) links every sound film to its original. The engine sound comes from [replaying commands in LibreCorsa](../../scripts/showcase/AUDIO.md). It follows Attack at Turn 7, Balanced against Original, Arc Park for the paired roads and the actual car during forecasts. The last image can hold after a failure. The engine stops with the recording.

Run these commands at the project root with Python 3.11 or later. Add a directory with the 16 MP4s to the second command to check the downloaded bytes. The repository includes code, aggregate results and checksums. Training recordings and step logs stay local. The [driver package](../../scripts/driver/export_report.md) includes weights for inference.

```sh
python3 scripts/limit/verify.py
python3 scripts/showcase/verify.py
```

## Credits

RISE Motordrome by Alp Yalay (LibreCorsa), [https://librecorsa.org](https://librecorsa.org). [Circuit license](https://github.com/sabdulmajid/librecorsa/blob/910669354127b71c3905c8cae0d31aefb695532a/public/tracks/rwanda_official/LICENSE.md) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). We used the unmodified short layout.

LibreCorsa rendered the original game footage. The LC26 uses the [Qvist Designs](https://qvistdesigns.framer.website/) car body and DeX steering wheel under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with Purple Sector tyres. We added instruments, captions and comparison views. LibreCorsa credits the F1 2026 Sound Pack’s Aston Martin bank. The original pack does not name the author. See [asset credits and changes](https://github.com/sabdulmajid/librecorsa/blob/910669354127b71c3905c8cae0d31aefb695532a/CREDITS.md) and [use conditions](https://github.com/sabdulmajid/librecorsa/blob/910669354127b71c3905c8cae0d31aefb695532a/README.md#license--credits). These are educational gameplay recordings.
