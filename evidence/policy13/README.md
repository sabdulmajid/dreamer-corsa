# Can the driver finish a faster lap?

**Yes on RISE Short.** The new driver beat the previous best of 1:45.642 in three scored starts. All three times fell within 0.256 seconds. On two new circuits the car stayed on the road, but it lost about half a second to the existing driver on each.

[Watch the 1:42.184 lap with engine sound](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.1.0-alpha.2/RISE-recovery.mp4) · [Run the driver](../../scripts/policy13/README.md) · [Download weights and records](https://github.com/sabdulmajid/dreamer-corsa/releases/tag/v1.1.0-alpha.2)

## How we chose the driver

The [earlier racing-line camera](../line12/README.md) helped on the first part of RISE Short. The car still left the road. We kept that camera, the original road network and DreamerV3’s memory fixed. We trained the policy that turns these signals into steering, throttle and brake commands. The [training notes](../../scripts/policy13/README.md) separate recorded commands from corrections calculated for earlier driving mistakes.

We tried two settings on development seed 9. The retrained policy alone left the road 2,388 m into the timed lap. Combining 40% of its commands with 60% of the original policy’s commands gave **1:42.368**. We [fixed that combination](selection.json) before testing it. Both policies read the same memory. Only the command sent to the car enters the next memory update.

## RISE Short on WATcloud

We used the LC26 in the original LibreCorsa simulation. The car starts at 5 m/s about 200 m before the clock starts. The game updates physics 500 times a second. The driver acts 25 times a second. Each pair used the same RTX 3090 renderer, starting state and first image. We kept every scored attempt. We varied the policy seed on the same training circuit.

| Policy seed | Original 1.12 | New driver | Peak speed of new driver |
|---|---:|---:|---:|
| 11 | Off track at 3,438 m | **1:42.184** | 295.1 km/h |
| 12 | 1:46.630 | **1:42.440** | 294.7 km/h |
| 13 | Off track at 3,436 m | **1:42.362** | 295.2 km/h |

The median was **1:42.362**. The previous best came from a different seed on a GTX 1080. Seed 12 was the only pair in which both cars finished. The gain in that pair was **4.190 s**. The mean absolute change over 100 ms fell 16.2% for steering and 23.8% for the signed pedal. These measures describe the controls. They do not measure passenger comfort.

| Native sector | Previous best | New best | Time saved |
|---|---:|---:|---:|
| 1 | 27.406 s | 26.020 s | 1.386 s |
| 2 | 38.386 s | 37.760 s | 0.626 s |
| 3 | 39.850 s | 38.404 s | 1.446 s |
| Total | 1:45.642 | 1:42.184 | **3.458 s** |

The gap to the [historical 1:25.688 reference](../line12/README.md) fell from 19.954 to 16.496 seconds. The reference supplied no training observations. It is a comparison on physics version 538, with no claim of optimality.

## What happened on new roads?

We reserved two new circuit families before choosing the policy. Their layout identifiers and parent hashes were absent from our training and previous test records. Each driver had one attempt per circuit on an Apple M2. The initial states and images matched. All four attempts finished without contact or time off the road.

| Layout seed | Length | Original adaptive-fast | New driver | Extra time | Change in steering movement | Change in pedal movement |
|---|---:|---:|---:|---:|---:|---:|
| 130269 | 2,725 m | 1:29.192 | 1:29.734 | +0.542 s | −2.8% | −8.5% |
| 130279 | 3,110 m | 1:41.704 | 1:42.184 | +0.480 s | −7.4% | −11.1% |

Movement uses the same 100 ms measure. The identical 1:42.184 times on layout 130279 and RISE came from different recordings. The new driver peaked near 114 km/h on the generated roads. Their curvature, speed settings and appearance differ from RISE.

The driver received no position, map, circuit identifier, teacher or clock. Its image selector used the camera network throughout RISE and road edges throughout both new circuits. On the latter, the learned path still adjusted the road estimate and supplied inputs to the policy. The two roads share the scenery used in training. This supports clean driving on new layouts within that setting. It cannot rule out memorization of RISE or establish that the learned racing line transfers at high speed.

## Can the driver correct a steering error?

We added 9% of full left steering for 160 ms on a straight. The driver received the actual resulting commands in its history. It received no warning. We required a measurable excursion, a temporary violation and a return inside the [predefined limits](pulse.md) by two seconds after release. Both drivers passed and drove cleanly until the 14.4 s test ended.

| Measurement | Original 1.12 | New driver |
|---|---:|---:|
| Peak sideways change from pulse onset | 1.116 m | 0.743 m |
| Peak absolute turn rate | 0.318 rad/s | 0.437 rad/s |
| Distance from road centre after 2 s | 0.485 m | 0.301 m |
| Speed after 2 s | 274.46 km/h | 273.15 km/h |

One pixel differed at reset. The cars were 34.61 m and 28.26 m past the start at pulse onset. The new driver moved less sideways but turned more sharply. This single pair on a straight cannot establish better recovery in corners.

## Check the evidence

- [RISE plan](rise.md) · [New-road plan](roads.md) · [Steering test](pulse.md) · [Results, file hashes and training record](results.json)
- We checked the simulator clock and recomputed 14,477 scored RISE commands, 10,045 new-road commands and 720 steering-test commands from saved inputs. Recomputing commands cannot reproduce the behavior of a fresh browser run with different pixels.
- The [film](../../scripts/policy13/film.py) shows all 2,710 decisions for seed 11 in order. It enlarges the actual 64 × 64 image. The display uses recorded positions for the map and interpolates the previous best at equal distance. Neither enters the driver. The [engine sound](../../scripts/showcase/AUDIO.md) comes from replaying the controls with the recorded poses. The other results are timing records without films.
- From the repository root, run `make check` to check the public summaries. Run `python3.11 evidence/policy13/verify.py PATH_TO_DOWNLOADS` to also check the downloaded `actor.npz` and `RISE-recovery.mp4`. Exact replays and training require the original local archives.
