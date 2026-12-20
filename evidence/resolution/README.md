# How much camera detail helps the LC26?

**Keep 64 × 64 for the current driver.** It gave the smallest average error on the target speed for an upcoming turn. A larger view helped some steering measures. No size won on every measure. The largest error increase came from testing a section of road that the camera network had never trained on.

These are **offline camera estimates** on RISE. This experiment trained small camera networks for comparison. It did not measure lap times or Dreamer's prediction accuracy at other sizes.

## Results on the reserved 1.4 km section

| Input | Bearing error | Target speed error | Correct turn direction | Camera time | Update time |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32 × 32 | 5.66° | 34.96 km/h | 88.0% | 0.317 ms | 8.48 ms |
| 64 × 64 | 4.98° | **31.99 km/h** | 91.4% | 0.566 ms | 41.28 ms |
| 96 × 96 | **4.87°** | 32.84 km/h | 93.0% | 2.014 ms | 107.91 ms |
| 128 × 128 | 5.21° | 34.05 km/h | **93.6%** | 2.434 ms | 174.40 ms |

Bearing measures where to aim relative to the car's current direction. Errors are mean absolute differences from labels. Lower is better. Turn direction counts only frames with at least 5° of true bearing to either side. The two test drivers and three seeds each have equal weight. A fixed prediction of the median training label gave 6.75° and 57.00 km/h error here. Timing measures only the camera on a shared CPU. Load varied substantially.

## Results on familiar sections in the same test drives

| Input | Bearing error | Target speed error | Correct turn direction |
| --- | ---: | ---: | ---: |
| 32 × 32 | 3.27° | 12.47 km/h | 96.3% |
| 64 × 64 | 2.80° | **10.83 km/h** | 98.5% |
| 96 × 96 | **2.77°** | 10.98 km/h | 98.5% |
| 128 × 128 | 2.87° | 10.98 km/h | 98.2% |

The 64-pixel pace error went from 10.83 to 31.99 km/h on the reserved section. The sections contain different turns, so this difference alone cannot establish memorization. Moving from 64 to 128 improved turn direction on the reserved section by 2.2 percentage points. It also increased pace error by 2.06 km/h and quadrupled raw image data. At 96 pixels the reserved bearing error fell by only 0.11°. Individual seeds changed the ranking. The study used 1,464 training images, 1,235 test images on familiar sections and 458 on the reserved section. Nearby frames are correlated. A robust follow-up needs fresh venues and closed-loop driving at equal training budgets.

## What reaches the driver?

LibreCorsa renders a 1,280 × 720 TV-pod view. The [game bridge](https://github.com/sabdulmajid/librecorsa/blob/910669354127b71c3905c8cae0d31aefb695532a/src/lib/research/bridge.ts#L45-L54) resizes the **whole view** to 64 × 64. Dreamer's world model sees all 4,096 RGB pixels. Its [separate camera network](../../python/corsa_learning/visual_actor.py) sees only rows 12 through 35. That band contains 1,536 pixels. Reducing the image size preserves the field of view, but fine detail can disappear. The original game recording keeps the full view.

| Input | Road crop | RGB per view | RGB at 25 Hz | World model input after encoding | World parameters |
| --- | --- | ---: | ---: | ---: | ---: |
| 32 × 32 | 32 × 12 | 3 KiB | 75 KiB/s | Rejected | — |
| 64 × 64 | 64 × 24 | 12 KiB | 300 KiB/s | 320 values | 533,813 |
| 96 × 96 | 96 × 36 | 27 KiB | 675 KiB/s | 640 values | 616,373 |
| 128 × 128 | 128 × 48 | 48 KiB | 1,200 KiB/s | 1,088 values | 731,957 |

Bytes count uncompressed 8-bit RGB only. They exclude encoding and transport overhead. The [shape check](shapes.json) traces the pinned DreamerV3 `size1m` encoder, recurrent dynamics and decoder. Parameter counts include those three components. The encoded input combines image features with motion. Tracing tests tensor dimensions without training.

The [encoder](../../vendor/dreamerv3/dreamerv3/rssm.py) halves the grid four times. It requires at least 3 × 3 cells at the end. A 32 × 32 view leaves only 2 × 2. A second trace enabled `agent.enc.simple.outer` and `agent.dec.simple.outer` at 32 pixels. This removes one factor of two in downsampling and upsampling. The names and shapes of all three world components’ parameters then matched the standard 64-pixel model. That makes a small-input experiment feasible. It does not establish equivalent behavior or compatible game capture. The 96 and 128 traces succeeded, but both changed weight shapes in the recurrent model and decoder. The current [game environment](../../python/corsa_env/game.py), camera branch and [policy replay](../../python/corsa_learning/audit_policy.py) enforce 64 × 64. Changing the CLI option alone cannot run a larger camera in the game.

## How the camera experiment worked

1. **Keep the video source fixed.** Verify five original LC26 recordings against [published RISE audits](../pace/README.md), including the video and state log hashes, frame times, track and physics ticks. Sample every third decision in the timed section at 25 Hz, or one sample per 120 ms. Exclude the approach and final frame. Resize each selected full-resolution frame directly to each size using the same bilinear pixel-center rule. Keep the same vertical band. The videos are compressed. At 64 × 64 the reconstructed crop differed from the corresponding original game samples by about 2.5–2.6 RGB levels on a 0–255 scale across the four motion recordings.
2. **Separate recordings and road sections.** Fit only on Motion 02–04. Exclude positions from 1,300 m up to 3,300 m on every training drive. Test on Motion 01 and a different driver, Dreamer 55. Report known road sections and the reserved 1,600–3,000 m section separately. Drop 300 m on both sides to limit overlap from labels that look ahead or behind. The reserved section includes West Hill Hairpin and Forest Crest. All recordings share one venue. Distant landmarks can still be visible.
3. **Define two measurable targets.** Bearing is the signed angle from the vehicle's forward direction to the road center 35 m ahead along the track. The pace target uses the [geometry-based speed profile](../../scripts/pace/fit_pace_camera.py) with a 66 m/s limit, 14 m/s² lateral acceleration, 9.5 m/s² acceleration and braking limits, and a 14 m margin. This is an engineered target. It does not establish a safe or optimal speed. Geometry and pose supply labels and split membership only. The network receives pixels alone.
4. **Match the training budget.** Every fit has 44,652 trainable parameters, the same three convolution stages and the same final layers. A fixed interpolation step maps non-64 feature grids to 3 × 8 before the final layers. At 64 pixels the features match the existing camera code. Each size uses 600 updates of 32 images at each of three paired seeds. The seeds fix initial weights, frame selection and horizontal reflection. Reflecting the image also reverses the bearing label. Test labels never enter training or normalization.
5. **Time the camera.** Run one direct-camera prediction at a time, including the mirrored view. Synchronize each call. Report the mean of three 100-call medians after five warm-up calls per fit. Mean update time excludes the first training step. These are local CPU measurements under shared load. They exclude video decoding, Dreamer, the game and renderer. A larger image changes the field covered by each convolution and the size of its feature grid. This comparison measures those effects together.

## Recheck the evidence

From the repository root with Python 3.11, the first command uses only public results and the standard library. The shape check needs the [project dependencies](../../docs/RUN_GAME.md).

```sh
python3 scripts/resolution/report.py
PYTHONPATH=python:. python scripts/resolution/shapes.py
```

To reproduce the exact fits, supply the five original recording directories and audited state logs from the local study. The full-resolution MP4s alone lack the position and motion labels. The private inputs stay outside Git. Add `--smoke` and choose a different output path for a small pipeline check.

```sh
export PYTHONPATH=python:.
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export XLA_FLAGS='--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'
python scripts/resolution/study.py --motion path/to/four-motion-runs \
  --dreamer55 path/to/dreamer-55/episode-000 --out camera-study.json
```

[Model and data code](../../scripts/resolution/study.py) · [Per-seed measurements](measurements.json) · [Regression tests](../../tests/learning/test_resolution_study.py)
