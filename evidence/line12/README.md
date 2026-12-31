# Following a racing line from the camera

**The new driver reached 3 km sooner on all three starts. It finished 0 of 3 laps.** The original driver finished one in **1:45.642**. This was an unfilmed LC26 run on RISE Short, the 5,340 m training circuit.

## The three matched attempts

These silent clips show the images the policy received, enlarged from 64 × 64 pixels. Select a clip for playback controls.

<table>
  <tr>
    <th>Run 4</th>
    <th>Run 5</th>
    <th>Run 6</th>
  </tr>
  <tr>
    <td align="center">
      <a href="https://aymanam.com/blog/dreamer-corsa#attempt-4">
        <picture>
          <source media="(prefers-reduced-motion: reduce)" srcset="../../docs/media/line12-run4-turn7.png">
          <img src="../../docs/media/line12-run4-turn7.gif" width="192" alt="The car crosses the edge of the road before the South Hairpin">
        </picture>
      </a>
    </td>
    <td align="center">
      <a href="https://aymanam.com/blog/dreamer-corsa#attempt-5">
        <picture>
          <source media="(prefers-reduced-motion: reduce)" srcset="../../docs/media/line12-run5-turn13.png">
          <img src="../../docs/media/line12-run5-turn13.gif" width="192" alt="The car spins and starts travelling back along the circuit">
        </picture>
      </a>
    </td>
    <td align="center">
      <a href="https://aymanam.com/blog/dreamer-corsa#attempt-6">
        <picture>
          <source media="(prefers-reduced-motion: reduce)" srcset="../../docs/media/line12-run6-turn7.png">
          <img src="../../docs/media/line12-run6-turn7.gif" width="192" alt="The car runs wide on the approach to the South Hairpin">
        </picture>
      </a>
    </td>
  </tr>
  <tr>
    <td>Off before Turn 7</td>
    <td>Spin after Turn 13</td>
    <td>Off before Turn 7</td>
  </tr>
</table>

Run 5 shows the spin. The car left the track later, after the clip ends. The [onboard replay with engine sound](https://aymanam.com/blog/dreamer-corsa#turn-13) shows a separate development run on a Mac at the same corner. [Download the onboard replay (MP4)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.1.0-alpha.1/RISE-Short-turn13.mp4).

## Which comparison counts?

Each pair used the same policy seed, renderer, starting state and initial image. The driver started at 5 m/s with a 200 m approach. We counted valid finishes first. No pair produced two clean lap times.

| WatCloud renderer and seed | Original 1.12 | Learned line, 40% | Time saved to 3 km |
|---|---|---|---:|
| RTX 2080 Ti, 4 | Off near Turn 7 | Off before Turn 7 | 1.703 s |
| GTX 1080, 5 | Off near Turn 7 | Spun after Turn 13 | 1.447 s |
| GTX 1080, 6 | 1:45.642 | Off before Turn 7 | 1.500 s |

After the failures, we compared the first 3 km, a distance all six drives reached. The new driver averaged **54.058 s** against **55.608 s**. At the midpoint of each metre we measured sideways distance from the median path of the three training demonstrations. The mean fell from **2.26 to 1.37 m**. Mean absolute steering and pedal changes over 100 ms fell 14.7% and 6.2%. These estimates stop before a fault or reversal. The final progress of seed 5 is lower than its first forward extent because the car drove backwards after spinning.

The 1:45.642 lap lost 6.030, 4.778 and 9.146 seconds by sector against McWheelyam’s recorded 1:25.688 on physics version 538. The 19.954 s gap is to a historical reference. We excluded that recording from training. The game clock gives lap and sector times. Turn times use interpolated 40 ms samples.

## What changed?

We [trained the camera](../../scripts/line12/README.md) for 4,000 updates on 51,257 examples. Dreamer’s memory, projection and driving policy stayed fixed. We used the car’s position offline to label the path 8, 16 and 32 m ahead. The driver received only the 64 × 64 image, speed and turn rate plus its own history. Every 40 ms it requested steering and a signed pedal. The simulator ran at 500 Hz with the teacher disabled.

On 2,434 eligible images from a separate recording of the same track, the new camera alone reduced mean speed error from 22.58 to 10.27 km/h. Mean sideways prediction errors were 0.29, 0.34 and 0.71 m. Predicting straight ahead did better at 8 m. Speed targets, path estimates and visual features changed together. The test cannot isolate any one change.

## Other starts

- **Selection.** Neither the new camera alone nor the 40% blend finished on Mac seed 7. The blend went farther and advanced under the selection rule. Its speed calculation limits the old estimate to the new estimate plus 4 m/s before mixing.
- **Other RISE runs.** Mac seed 7 also failed with the original, 16% and 25% settings. A separate bounded correction failed on seed 8. The three unmatched RTX 3090 originals finished in 1:46.264 and 1:45.762 with one failure. We excluded them from paired scores because the renderer changed.
- **Two new layouts.** On layout 120269 the original and new driver collided after 143.8 and 148.3 timed metres. On layout 120279 they collided after 154.1 and 165.1 m. We kept both layout families out of training and selection.
- **Separate road-edge test.** On layout 120289 both drivers finished 2,584 m. A 15% bounded camera correction added 0.192 s to road-edge guidance alone. Average changes in steering and pedal fell 1.38% and 6.56%. This single comparison does not establish transfer.

## Check the records

The study used [source base 764192f](https://github.com/sabdulmajid/dreamer-corsa/tree/764192f4727b47299fe36c8dec1c18e4bdae5a19) plus the changes identified by source hashes in [results.json](results.json). It records the game commit, track splits, file hashes, checkpoints, seeds, simulation times and every failure. We reproduced 37,603 decisions from stored observations. The private recordings are required for exact replay.

For the onboard replay we used the Mac development run (seed 7) with 40% racing-line guidance. We recreated the engine sound from telemetry. Controls and poses matched exactly. The worst re-rendered camera frame exceeded our image limit. Its mean channel difference was 1.24 levels out of 255 against a limit of 1.00. We kept the failed check.

You can [download the experimental camera](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.1.0-alpha.1/line.npz), [inspect all 21 starts](results.json) or [compare turn times](turns.csv).

From the repository root, use Python 3.11 or later to check the published totals. The optional second command checks the five downloaded release assets. Git stores the turn table with LF line endings. The checker restores CRLF before comparing it to the release digest.

```sh
python3 evidence/line12/verify.py
python3 evidence/line12/verify.py --assets path/to/downloads
```
