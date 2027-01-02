# Three clean laps under 1:43 on RISE Short

Our LC26 driver completed the three scored starts on RISE Motordrome Short in **1:42.184, 1:42.440 and 1:42.362**. Each beat the previous best of 1:45.642. On two unfamiliar layouts the same driver finished cleanly and lost about half a second per lap to the existing adaptive driver.

[Watch the fastest lap](https://aymanam.com/blog/dreamer-corsa#fastest-lap) or [download the side-by-side replay](https://aymanam.com/downloads/dreamer-corsa/RISE-side-by-side.mp4) (1080p, 47 MB).

[Training and setup](../../scripts/policy13/README.md), [all measurements](results.json) and [release files](https://github.com/sabdulmajid/dreamer-corsa/releases/tag/v1.1.0-alpha.2) are available for the same driver.

## Which driver did we race?

The [first racing-line experiment](../line12/README.md) brought the car closer to the instructor’s path over the first 3 km. The car still went off track on all three scored starts with that camera. We then retrained the policy to choose controls from the new camera readings and DreamerV3’s memory. We kept both camera networks and the world model fixed.

We used a separate start on RISE Short to choose between two settings.

| Development test, seed 9 | Result |
| --- | ---: |
| Retrained policy alone | Off track after 2,388 m |
| 40% retrained commands + 60% original commands | 1:42.368 |

Every 40 ms, the **blended driver** combines two steering requests and two pedal requests. Both policies see the same recent history. The game receives one steering command and one pedal command. We [locked the weights and mix](selection.json) before scoring the driver. The development lap does not count toward the three tests.

## How much faster was it?

We set [one target](rise.md) before testing. The blended driver had to finish all three starts below 1:45.642 with no contact or time off track. We counted every attempt. The game measured the lap after a 200 m approach.

| Policy seed | Original RISE driver | Blended driver | Blended driver’s top speed |
| ---: | ---: | ---: | ---: |
| 11 | Off track at 3,438 m | **1:42.184** | 295.1 km/h |
| 12 | 1:46.630 | **1:42.440** | 294.7 km/h |
| 13 | Off track at 3,436 m | **1:42.362** | 295.2 km/h |

The median was **1:42.362**. Just **0.256 s** separated the fastest and slowest laps. Each seed changes how Dreamer samples its internal state. The trained weights and circuit stayed fixed. These three starts measure repeatability on a familiar track.

### Comparing best laps gives a gain of 3.458 seconds

The [previous best](../line12/README.md) came from an earlier run on a GTX 1080. The new best came from seed 11 on an RTX 3090. The game recorded the following times for the three sections of the 5,340 m circuit.

| Sector | Previous best | New best | Time saved | Gap to the historical reference |
| --- | ---: | ---: | ---: | ---: |
| 1 | 27.406 s | 26.020 s | 1.386 s | 4.644 s |
| 2 | 38.386 s | 37.760 s | 0.626 s | 4.152 s |
| 3 | 39.850 s | 38.404 s | 1.446 s | 7.700 s |
| **Lap** | **1:45.642** | **1:42.184** | **3.458 s** | **16.496 s** |

Sector 3 produced the largest gain. It also accounts for nearly half the remaining gap. The reference is McWheelyam’s [recorded 1:25.688 on physics version 538](../line12/results.json). We excluded that recording from training. It gives us a fixed comparison for this version of LibreCorsa. The fastest possible lap remains unknown.

### The only pair with two finishes gives a gain of 4.190 seconds

For each pair we matched the starting state, first image, policy seed and renderer. Only **seed 12** produced two valid times. We cannot assign a time difference to the two failures.

| Seed 12 measurement | Original RISE driver | Blended driver |
| --- | ---: | ---: |
| Lap time | 1:46.630 | 1:42.440 |
| Top speed | 290.2 km/h | 294.7 km/h |
| Time at 95% throttle or more | 56.846 s | 45.200 s |
| Share of timed lap at 95% throttle or more | 53.3% | 44.1% |
| Share of timed lap at 5% brake or more | 17.1% | 17.3% |
| Mean steering change over 100 ms | 0.0313 | 0.0262 |
| Mean pedal change over 100 ms | 0.1633 | 0.1245 |

The blended driver spent **11.646 seconds less** at 95% throttle or more. Its average steering change fell **16.2%** and its average pedal change fell **23.8%**. We compared the game’s applied controls 100 ms apart and averaged the absolute differences. One unit means steering from centre to full lock or moving from zero to full throttle or brake. This measures control movement. A single pair cannot tell us which change made the lap faster.

### From the South Hairpin to Lakeside

The blended driver reached Turn 7 at 95.8 km/h, a little slower than the original at 98.6 km/h. Fifty metres later it was travelling at 130.7 km/h against 111.8 km/h. The 367 metres from Turn 7 to Turn 8 took 8.207 seconds instead of 8.968. That section accounted for **0.761 seconds** of the 4.190-second gain on seed 12. The [fastest lap on video](https://aymanam.com/blog/dreamer-corsa#fastest-lap) came from seed 11.

The [75 samples behind the speed chart](south-hairpin.csv) start at the Turn 7 marker, 3,427 metres into the lap. We used [linear interpolation](../../scripts/pace/gap.py#L19-L44) between observations 40 ms apart. The table gives speeds and elapsed times every 5 metres and at the Turn 8 marker. The last four columns give the recorded times on either side of each estimate.

## Did the car recover from a steering error?

We added 9% of full left steering for 160 ms on a straight. The driver received no warning. Its memory included the actual command sent to the car. We ran this [short test](pulse.md) once per driver on an Apple M2 using seed 10.

| Measurement | Original RISE driver | Blended driver |
| --- | ---: | ---: |
| Largest sideways change from the starting offset | 1.116 m | 0.743 m |
| Highest absolute turn rate | 0.318 rad/s | 0.437 rad/s |
| Distance from road centre two seconds after release | 0.485 m | 0.301 m |
| Speed at that point | 274.46 km/h | 273.15 km/h |

**Both recovered.** Each car moved at least 0.5 m sideways and briefly exceeded the turn-rate limit. By two seconds after release, the last ten readings for each car met all three limits. The car stayed within 2 m of the road centre, turned at most 0.30 radians per second and travelled at least 55 m/s.

Neither car ever crossed the 2 m boundary during the measurement. The blended driver moved less sideways and reached a higher turn rate. At the start of the disturbance, the original car was 34.61 m past the timing line. The other was 28.26 m past it. One initial pixel differed. Both stayed on track until the test ended at 14.4 seconds. This test tells us little about recovery from a spin or a missed corner.

## Did the speed gain carry over to new circuits?

**No.** We reserved [two new layouts](roads.md) before selecting the policy. The roads had different turns and familiar scenery. We compared the blended driver with the existing **adaptive driver** (`adaptive-fast`), which can already follow visible road edges. Each had one attempt per circuit on an Apple M2. Both started with identical vehicle states and images on each road.

| Circuit length and layout seed | Adaptive driver | Blended driver | Extra time |
| --- | ---: | ---: | ---: |
| 2,725 m (130269) | 1:29.192 | 1:29.734 | +0.542 s |
| 3,110 m (130279) | 1:41.704 | 1:42.184 | +0.480 s |

All four runs finished without contact or time off track. Average steering changes fell by 2.8% on the shorter circuit and 7.4% on the longer one. Pedal changes fell 8.5% and 11.1%. We used the same 100 ms measure as on RISE. The 1:42.184 on the longer road happens to match the best RISE time. They are separate recordings.

Both drivers used the road edges on **every decision** here. The blended driver also used the learned path to adjust its estimates. Top speed was about 114 km/h. On RISE the blended driver used the camera network throughout and reached 295 km/h.

The earlier camera experiment used [different roads and different guidance](../line12/README.md#other-starts). Its two crashes and these two clean finishes cannot isolate the effect of retraining. Finishing unfamiliar turns with familiar scenery leaves open whether the driver recognizes RISE from its appearance.

## Check the evidence

The [release](https://github.com/sabdulmajid/dreamer-corsa/tree/v1.1.0-alpha.2) identifies the code. [results.json](results.json) records the game version, model and track hashes, settings, seeds, simulation times and outcomes. WATcloud hosted the RISE timing runs. The LC26 started at 5 m/s. LibreCorsa ran 500 physics updates per second with 25 driver decisions per second.

| Scored test | Drives | Commands reproduced from saved inputs |
| --- | ---: | ---: |
| RISE Short | 6 | 14,477 |
| Steering error | 2 | 720 |
| Unfamiliar circuits | 4 | 10,045 |
| **Total** | **12** | **25,242** |

The side-by-side replay shows all 2,710 decisions from seed 11 in order. The left view enlarges the images the model received. We replayed the recorded controls in LibreCorsa to render the onboard view on the right. The map and time difference come from the recordings and appear only in the display. The [engine sound](../../scripts/showcase/AUDIO.md) comes from replaying the commands with the recorded poses. The other tests have timing records only.

Run `make check` from the repository root to check the public records. The verifier expects the [original release video](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.1.0-alpha.2/RISE-recovery.mp4) made with [film.py](../../scripts/policy13/film.py). The side-by-side replay has a different file name and checksum. To check `actor.npz` and `RISE-recovery.mp4`, run `python3.11 evidence/policy13/verify.py PATH_TO_DOWNLOADS`. Recomputing the original commands requires the private recordings. A new browser run can differ.
