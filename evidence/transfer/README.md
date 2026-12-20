# Can the LC26 finish a circuit it has never seen?

**Road Edges completed two new layouts on the first attempt. Early Brake crashed on both.** The drivers used the same DreamerV3 world model and actor. We changed how the camera estimates bends and how it sets target speed.

[Watch both starts and finishes in 30 seconds](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/new-roads.mp4) · [Four complete recordings](#test-results) · [Project overview](../../README.md)

[![Arc Park and Switchback in blue for training, North Loop and South Loop in green for testing. The white marks show the timing lines and direction of travel.](layouts.png)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/new-roads.mp4)

The maps use [LibreCorsa road samples at one scale](../../scripts/showcase/roads.py). The white markers show the timing lines. Project names identify the four layouts. The [test plan](plan.json) records the generator seeds and mirror settings.

## Test results

Both on-screen driver names identify [checkpoint `fbcb61adffb3`](https://github.com/sabdulmajid/dreamer-corsa/blob/7b7d830/evidence/transfer/freeze.json). Early Brake uses its original camera. Road Edges uses camera calibration `931e64ceca94`.

Each link opens a complete MP4 with controls and engine audio. The simulator measures lap time between consecutive crossings of the timing line. Both runs on each circuit use the same approach from 5 m/s. Peak speed includes the approach. Distance counts valid progress after the line. A crash has no lap time.

| Test road | Driver and full video | Game result | Valid distance | Peak km/h |
| --- | --- | ---: | ---: | ---: |
| North Loop | [Road Edges](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/north-loop-road-edges.mp4) | **1:35.268** | 2,686.73 m | 107.29 |
| North Loop | [Early Brake](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/north-loop-early-brake.mp4) | Collision | 167.29 m | 188.08 |
| South Loop | [Road Edges](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/south-loop-road-edges.mp4) | **1:40.386** | 2,877.73 m | 107.28 |
| South Loop | [Early Brake](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/south-loop-early-brake.mp4) | Collision | 179.93 m | 192.54 |

Both completed laps had zero time off track and zero wall contact from reset. All **5,499 applied actions** passed replay. The [audit](results.json) includes a further four final observations whose action outputs never went to the car.

**What happened at the first bend?** After the test we compared the 25 Hz samples from 120 m to just before 160 m. Early Brake averaged 183.9 km/h on North Loop and 187.8 on South Loop. Road Edges averaged 97.5 and 100.0 km/h. The faster approaches ended in collisions. These measurements describe the runs. They cannot tell us which change prevented a crash.

## What changed

1. **Make the training data.** The route-aware reference completed [Arc Park](../variants/generated-reference-0.json) and [Switchback](../variants/generated-reference-1.json). It recorded 2,983 and 2,380 transitions. Each connects an image and command to the next observation. During training we used the road center 18 m ahead to label the bend needed to reach it.
2. **Learn to read the bend.** A hand-written detector finds grey road between green shoulders in three rows of the 64 × 64 camera image. A linear fit learns how those three offsets predict the signed curvature. The sign tells the driver which way to turn. [Training counts and errors](calibration.training.json)
3. **Set a target speed.** We used a hand-written rule based on the median reference speed and estimated bend. The rule requests lower speeds in sharper bends. It limits the target to 21–32 m/s. The actor remains free to choose the pedal position. [Equations and refit commands](../../scripts/transfer6/README.md)
4. **Keep the driver fixed.** Both versions use the same Early Brake checkpoint. Dreamer updates its memory from observations and previous controls. The actor uses that memory, speed, turn rate and the two camera estimates. It receives no map, track ID, position, distance, lap time or teacher command.

### Would slowing down alone have worked?

We tested this question separately on **training roads only**. We kept Early Brake’s original estimate of the bend and gave it Road Edges’ speed rule. Both runs peaked near 107 km/h. Both hit the wall. Valid progress changed by less than 2 m on each road. With the new bend estimate, Road Edges finished [Arc Park in 1:34.910](arc-park-audit.json) and [Switchback in 1:20.512](switchback-audit.json). [Full control experiment](../controls/README.md)

## How we kept the test separate

We [registered the two test parents](https://github.com/sabdulmajid/dreamer-corsa/commit/9118024) and grouped each parent with its mirrors and variants. After the training checks, we [published the frozen code and hashes](https://github.com/sabdulmajid/dreamer-corsa/commit/7b7d830) before generating either test road. No test observations went into the fit. There was one attempt per pair. We kept all four.

This is evidence of transfer to **two new layouts in one generator**. The roads are flat and 12 m wide. They share a camera angle, asphalt and green shoulders. The detector depends on those colors. We have no reliability estimate across starts. These results cannot establish that Dreamer’s memory is necessary or that the fast RISE settings transfer.

## Verification

Run `python3 scripts/transfer6/results.py` with Python 3.11 or later. Add `--videos DIRECTORY` for the four full MP4s. The [comparison](comparison.json) aligns the first 12 seconds from reset, holds the failed view at contact and closes with the final six seconds of both clean runs. Engine audio follows the right view. See [audio reconstruction](../../scripts/showcase/AUDIO.md) and [credits](../showcase/README.md#credits).

The [research interface](../../docs/ACTUAL_GAME.md) records the game camera, native timing and controls. We checked the actor’s outputs against its own saved observations. This checks decision replay. It does not repeat a drive under new conditions. Full weights and per-step logs remain local.
