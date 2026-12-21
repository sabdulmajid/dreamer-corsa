# How much faster can the LC26 go on RISE Short?

[Watch 1:45.766 with engine sound](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.8.1/rise-1.12-gpu.mp4) · [Watch 1:46.518](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.8.0/rise-1.08.mp4) · [Project overview](../../README.md) · [Earlier runs and failures](../speed/README.md)

The **1.12 setting saved 1.614 s** against the 1.04 camera setting. It improved all three sectors on the RTX 3090. We changed how the driver interprets the camera’s speed estimate. A second recording of 1.12 on a Mac ended off track.

| Speed setting | Sector 1 (s) | Sector 2 (s) | Sector 3 (s) | Game time | Peak km/h | Time at ≥95% throttle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [1.04 · previous](../speed/higher-target/profile.json) | 27.960 | 39.208 | 40.212 | 1:47.380 | 290.7 | 41.65% |
| [1.08](rise108/profile.json) | 27.694 | 38.702 | 40.122 | 1:46.518 | 293.8 | 48.94% |
| [1.12](rise112/profile.json) | 27.372 | 38.586 | 39.808 | **1:45.766** | 290.7 | 52.95% |

We ran one WATcloud attempt per new setting under the [published plan](plan.json). RISE Short was a training circuit. A single fixed start on this track cannot establish repeatability, performance on new roads or an optimal lap.

## What changed

The camera estimates a bend and a target speed. Its last layer predicts the difference between the target and 72 km/h. The **setting** multiplies this difference. Each run starts from the same [original camera](../limit/d-training.json). We applied no further training.

For a target of 252 km/h, the 1.08 setting gives `72 + 1.08 × (252 − 72) = 266.4 km/h`. Targets below 72 km/h decrease. The learned policy still chooses the steering and pedal inputs. This setting cannot force an 8% increase in the car’s speed.

The [calibration records](calibrations.json) identify the original 16 speed weights. We checked that only these weights changed. The bend output stayed identical on 111 sampled frames from the earlier baseline drive. The speed calculation agreed within 0.0001 m/s for [1.08](rise108/checked.json) and [1.12](rise112/checked.json).

## How to read the lap

The LC26 starts at 5 m/s before the line. The recording includes the approach. The 1.08 lap starts about six seconds into the video. The game requires two line crossings for this time. We also require zero off-track time and zero wall contact from reset. All three GPU runs passed.

The quickest time came with a lower peak speed than 1.08. The 1.12 driver spent more time at or above 95% throttle and improved all three sector times.

The driver issues 25 commands per second. Peak speed uses samples at this rate during the timed lap. The throttle percentage uses the game’s 500 physics updates per second. Average speed over the nominal 5.34 km course rose from 179.03 to 181.76 km/h.

The [saved public replay](../limit/leader.json) finished in 1:25.688. That leaves the 1.12 run 20.078 s behind. The [circuit-specific teacher](../pace/README.md) finished in 1:32.820, 12.946 s ahead. For the 1.08 run, [turn estimates](rise108/splits.json) put 6.953 s of its 20.830 s gap between the Turn 1 and Turn 4 markers. The public car reached the line at 274.1 km/h. The first timed sample at 1.08 was 233.6 km/h. The approach, setup and driving line can differ. These estimates identify where to investigate. They cannot establish the cause of the gap.

## Why keep the 1.12 failure?

[Watch the complete Apple M2 attempt with engine sound](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.8.0/rise-1.12.mp4) · [Game audit](apple-m2/audit.json) · [Exit telemetry](apple-m2/exit.json) · [Film checks](apple-m2/film.json)

On a separate Apple M2 run, the LC26 went off track after Turn 13. It reached **295.94 km/h** earlier in the attempt and recorded **no valid lap**. This trial used CPU inference, Chrome and a local Next.js server. The table above uses the matched WATcloud configuration.

| Time since reset | Track position | Forward speed | Requested pedal | Time off track |
| ---: | ---: | ---: | ---: | ---: |
| 96.92 s | 4,637 m | 125.74 km/h | 99.49% throttle | 0 s |
| 98.92 s | 4,693 m | 34.87 km/h | 99.98% throttle | 0.028 s |
| 99.32 s | 4,698 m | 43.78 km/h | 99.99% throttle | 0.428 s |

Each row shows the request that led to that sample. The car lost speed while the driver requested nearly full throttle at the sampled points. The run ended with no wall contact. The readings alone cannot tell us whether different steering, braking or throttle would have prevented the departure.

An earlier [unfilmed local check](../demo/README.md) returned 105.806 seconds on the game clock with the same setting and seed. Its controls first differed from this drive at decision index 2, counting from zero. A difference larger than 0.01 in at least one requested control appeared at index 67. We lack the earlier camera stream, so we cannot identify the cause. A single finish gives little evidence of repeatability.

We separately replayed the recorded inputs through the [public weights](../../scripts/driver/export_report.md) with `--driver gain-1.12`. [All 2,484 proposed commands matched](apple-m2/portable.json), including the unused final output. The [original checkpoint replay](apple-m2/policy-replay-audit.json) also matched both recurrent state arrays. This checks the same inputs. Live drives can produce different inputs.

## Did the car just brake too late?

Near 4,623 m, the Mac driver requested **96.6% braking**. The same 1.12 setting on the GPU requested 20.1% braking. Near 4,650 m all three attempts requested at least 98.9% throttle. By 4,670 m the Mac car was still turning right while the 1.12 GPU car had started turning left.

| Marker | 1.08 on GPU | 1.12 on GPU | 1.12 on Mac |
| --- | ---: | ---: | ---: |
| 4,650 m · turn rate | +30.43°/s | +37.90°/s | +68.15°/s |
| 4,670 m · turn rate | +5.49°/s | −15.38°/s | +66.10°/s |
| 4,670 m · offset | −2.55 m | −1.91 m | −2.53 m |
| 4,693 m · offset | −1.21 m | −0.37 m | +6.31 m, off track |

Positive turn rate means [turning right](https://github.com/sabdulmajid/librecorsa/blob/910669354127b71c3905c8cae0d31aefb695532a/src/lib/sim/f12026-car/F12026CarSim.ts#L3631-L3634). Offset is the signed distance from the road centerline. At the last marker, the failed car had crossed to the other side of the road. The game reports [velocity along the car’s forward axis](https://github.com/sabdulmajid/librecorsa/blob/910669354127b71c3905c8cae0d31aefb695532a/src/lib/sim/f12026-car/F12026CarSim.ts#L1895-L1897). In a slide, the car can move sideways even when its forward speed drops.

The [comparison code](../../scripts/driver/turn13.py) takes the closest sample on the timed lap within one metre of each marker. It leaves missing points empty. We selected these positions after the failure. The [three traces](turn13.json) cover two platforms and two settings. They show where the cars diverged. They cannot isolate the cause.

## Check the evidence

Use Python 3.11 or newer from the repository root. The first command needs only the public files. The second also checks downloaded copies of the three new films.

```sh
python3 scripts/driver/verify_speed.py
python3 scripts/driver/verify_speed.py --film rise-1.08.mp4 --cpu-film rise-1.12.mp4 --gpu-film rise-1.12-gpu.mp4
```

The [1.12 game audit](rise112/audit.json) checked 55,940 physics ticks. The [replay](rise112/policy-replay-audit.json) reproduced 2,798 outputs exactly. The [film report](rise112/film.json) covers every frame and the [audio reconstructed with recorded poses](../../scripts/showcase/AUDIO.md#sound-for-the-145766-lap).

The [1.08 game audit](rise108/audit.json) checked the original circuit, LC26, image hashes and 56,320 physics updates. The [policy replay](rise108/policy-replay-audit.json) ran separately on the RTX 3090. It reproduced both control outputs and both recurrent state arrays exactly for 2,817 saved observations. The last observation has no following driving step.

The public verifier checks those reports against the [protocol](rise108/evaluation-protocol.json), [game result](rise108/results.json), [film record](rise108/film.json) and original calibration. It recomputes the 16 adjusted weights and checks their hashes. The raw trajectories and training checkpoints remain outside this folder. Checking the reports does not repeat the GPU run.

To try this setting after [local setup](../../README.md), run `make demo DRIVER_ARGS="--driver gain-1.08"`. This drives a fresh lap. Hardware and numerical differences can change the result.
