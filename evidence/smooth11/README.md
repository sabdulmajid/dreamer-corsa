# Does smoothing the controls improve a lap?

On RISE Short, the original driver and the driver with smoother controls each finished **two of six** paired starts. Both finished together once. In that pair the filter reduced steering changes by 23.4% and pedal changes by 14.2%. It added 0.212 seconds to the lap.

[All 33 starts](trials.csv) · [Source, model and recording hashes](manifest.json) · [Run the experiment](../../scripts/smooth11/README.md)

## Six pairs on the training circuit

Each pair used the same hardware and policy seed. The car started at 5 m/s, about 200 m before the timing line. We used the released LC26 driver with its 1.12 speed calibration. The filter reduced small steering and pedal changes but passed stronger braking requests through immediately. The model weights stayed fixed.

| Hardware | Seed | Original | Smoothed |
|---|---:|---:|---:|
| Apple M2 | 1 | Off track | 1:46.108 |
| Apple M2 | 2 | Off track | Off track |
| Apple M2 | 3 | 1:46.134 | Off track |
| RTX 4090 | 1 | Off track | Off track |
| RTX 4090 | 2 | 1:45.688 | 1:45.900 |
| RTX 4090 | 3 | Off track | Off track |

[Watch the 1:46.108 Mac replay with engine sound](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.1.0-alpha.1/RISE-Short-smooth.mp4). It shows the smoothed Apple M2 run with seed 1. All 56,120 applied control samples and 2,807 vehicle states matched the recording. The film includes the approach and a two-second hold after the finish. A separate attempt to replay GPU commands on the Mac exceeded the control tolerance. We excluded that render.

We measured the absolute change in applied steering and in throttle minus brake over 100 ms. We averaged these values across each timed lap. One unit means full pedal travel or steering from centre to full lock. Smaller changes indicate steadier controls. They do not establish a more comfortable ride.

All six pairs completed the first 3 km. Over that section, the median reductions were 22.9% for steering and 17.0% for pedals. The smoothed driver took a median 172.5 ms longer. We chose this distance after seeing the first failures. The sample is too small to establish a reliable lap-time effect.

## Additional starts

- **Extra throttle.** We tested two strengths on the original four hardware and seed combinations. The lower setting finished twice. The higher setting failed all four starts.
- **Speed estimates.** Five exploratory Mac runs retained the command filter. Smoothing the speed estimate alone finished in 1:46.270. Adding up to 5% or 10% to the estimated speed difference failed. The fixed 1.16 and 1.20 settings also failed.
- **One unseen circuit.** On a reserved 2,582 m road, all four control settings using the RISE camera hit a barrier about 152 m after the timing line. The adaptive driver selected road edges for every frame and finished all four starts. One layout cannot establish generalization.

Across the 25 RISE attempts, 18 failed. We kept all 25 records, including the five exploratory starts. The new circuit accounts for eight more records. Each had one attempt.

## Verification

Run `python3.11 evidence/smooth11/check.py` from the repository root. To verify the film too, add `--video /path/to/RISE-Short-smooth.mp4`. The checker verifies the published table, experiment code hashes and comparison arithmetic without running the simulator.

The local audit reproduced all 54,592 RISE decisions from recorded images and motion. On the additional layout we checked the saved proposals, filtered controls and game records. That harness did not store images for a second inference pass. The raw traces and camera recordings stay outside Git.

The [manifest](manifest.json) identifies the base commit and hashes the added source files. Each [trial](trials.csv) records the policy seed, renderer hardware, camera, filter, total simulation time, valid lap time when available, distances from reset and the timing line, and trace hash. An empty lap time means the game did not score a clean finish.
