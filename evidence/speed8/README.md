# How much faster can the LC26 go on RISE Short?

[Watch the 1:46.518 lap with engine sound](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.8.0/rise-1.08.mp4) · [Project overview](../../README.md) · [Earlier runs and failures](../speed/README.md)

The **1.08 setting saved 0.862 s** against the previous camera driver. The biggest gain was in sector 2. Both runs used the same trained driver. We changed how it interprets the camera’s speed estimate.

| Speed setting | Sector 1 (s) | Sector 2 (s) | Sector 3 (s) | Game time | Peak km/h | Time at ≥95% throttle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [1.04 · previous](../speed/higher-target/profile.json) | 27.960 | 39.208 | 40.212 | 1:47.380 | 290.7 | 41.65% |
| [1.08](rise108/profile.json) | 27.694 | 38.702 | 40.122 | **1:46.518** | **293.8** | 48.94% |
| [1.12](rise112/checked.json) | — | — | — | GPU result pending | — | — |

The [plan](plan.json) calls for one WATcloud attempt per new setting. The comparison is incomplete. RISE Short was a training circuit. A single fixed start on this track cannot establish repeatability, performance on new roads or an optimal lap.

## What changed

The camera estimates a bend and a target speed. Its last layer predicts the difference between the target and 72 km/h. The **setting** multiplies this difference. Each run starts from the same [original camera](../limit/d-training.json). We applied no further training.

For a target of 252 km/h, the 1.08 setting gives `72 + 1.08 × (252 − 72) = 266.4 km/h`. Targets below 72 km/h decrease. The learned policy still chooses the steering and pedal inputs. This setting cannot force an 8% increase in the car’s speed.

The [calibration records](calibrations.json) identify the original 16 speed weights. We checked that only these weights changed. The bend output stayed identical on 111 sampled frames from the earlier baseline drive. The speed calculation agreed within 0.0001 m/s for [1.08](rise108/checked.json) and [1.12](rise112/checked.json).

## How to read the lap

The LC26 starts at 5 m/s before the line. The recording includes the approach. The 1.08 lap starts about six seconds into the video. The game requires two line crossings for this time. We also require zero off-track time and zero wall contact from reset. Both completed GPU runs passed.

The driver issues 25 commands per second. Peak speed uses samples at this rate during the timed lap. The throttle percentage uses the game’s 500 physics updates per second. Average speed over the nominal 5.34 km course rose from 179.03 to 180.48 km/h.

The [saved public replay](../limit/leader.json) finished in 1:25.688. That leaves a 20.830 s gap. The [turn estimates](rise108/splits.json) put 6.953 s of that gap between the Turn 1 and Turn 4 markers. The public car reached the line at 274.1 km/h. Our first timed sample was 233.6 km/h. The approach, setup and driving line can differ. These estimates identify where to investigate. They cannot establish the cause of the gap.

## Why keep the 1.12 failure?

[Watch the complete Apple M2 attempt with engine sound](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.8.0/rise-1.12.mp4) · [Game audit](apple-m2/audit.json) · [Exit telemetry](apple-m2/exit.json) · [Film checks](apple-m2/film.json)

On a separate Apple M2 run, the LC26 went off track after Turn 13. It reached **295.94 km/h** earlier in the attempt and recorded **no valid lap**. This trial used CPU inference, Chrome and a local Next.js server. The table above uses the matched WATcloud configuration.

| Time since reset | Track position | Speed | Requested pedal | Time off track |
| ---: | ---: | ---: | ---: | ---: |
| 96.92 s | 4,637 m | 125.74 km/h | 99.49% throttle | 0 s |
| 98.92 s | 4,693 m | 34.87 km/h | 99.98% throttle | 0.028 s |
| 99.32 s | 4,698 m | 43.78 km/h | 99.99% throttle | 0.428 s |

Each row shows the request that led to that sample. The car lost speed while the driver requested nearly full throttle at the sampled points. The run ended with no wall contact. The readings alone cannot tell us whether different steering, braking or throttle would have prevented the departure.

An earlier [unfilmed local check](../demo/README.md) returned 105.806 seconds on the game clock with the same setting and seed. Its controls first differed from this drive at decision index 2, counting from zero. A difference larger than 0.01 in at least one requested control appeared at index 67. We lack the earlier camera stream, so we cannot identify the cause. A single finish gives little evidence of repeatability.

We separately replayed the recorded inputs through the [public weights](../../scripts/driver/export_report.md) with `--driver gain-1.12`. [All 2,484 proposed commands matched](apple-m2/portable.json), including the unused final output. The [original checkpoint replay](apple-m2/policy-replay-audit.json) also matched both recurrent state arrays. This checks the same inputs. Live drives can produce different inputs.

## Check the evidence

Use Python 3.11 or newer from the repository root. The first command needs only the public files. The second also checks downloaded copies of both films.

```sh
python3 scripts/driver/verify_speed.py
python3 scripts/driver/verify_speed.py --film rise-1.08.mp4 --cpu-film rise-1.12.mp4
```

The [game audit](rise108/audit.json) checked the original circuit, LC26, image hashes and 56,320 physics updates. The [policy replay](rise108/policy-replay-audit.json) ran separately on the RTX 3090. It reproduced both control outputs and both recurrent state arrays exactly for 2,817 saved observations. The last observation has no following driving step.

The public verifier checks those reports against the [protocol](rise108/evaluation-protocol.json), [game result](rise108/results.json), [film record](rise108/film.json) and original calibration. It recomputes the 16 adjusted weights and checks their hashes. The raw trajectories and training checkpoints remain outside this folder. Checking the reports does not repeat the GPU run. Add `--require-complete` to fail if a GPU result is pending.

To try this setting after [local setup](../../README.md), run `make demo DRIVER_ARGS="--driver gain-1.08"`. This drives a fresh lap. Hardware and numerical differences can change the result.
