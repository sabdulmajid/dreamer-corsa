# What made the LC26 faster on RISE Short?

**Higher Target led the v0.7 speed study at 1:47.380.** It saved 1.084 seconds against Early Brake. The time fell 17.6% from the Original driver’s 2:10.354. The [circuit-fitted teacher](../pace/README.md) was still 14.560 s faster. The [public V2 replay recorded for this study](../limit/leader.json) was 21.692 s faster. Neither comparison establishes an optimum. Higher Target averaged 179.03 km/h. It gained 0.446, 0.202 and 0.436 s in sectors 1, 2 and 3.

[Later speed tests](../speed8/README.md) · [Project overview](../../README.md) · [Unseen circuits](../transfer/README.md) · [Earlier timed runs](../limit/README.md) · [Film guide](../showcase/README.md)

## One GPU attempt per driver

Select a name for the complete recording. WATcloud used the same pinned game build and an RTX 3090 for each attempt. Sector times use seconds. Peak speed uses 25 Hz observations on the timed lap or the entire attempt if it failed. Full throttle means at least 95% input. Its share uses the game’s 500 Hz physics ticks on clean timed laps.

| Driver | Sector 1 | Sector 2 | Sector 3 | Game result | Peak km/h | Full throttle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Early Brake](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/early-brake.mp4) | 28.406 | 39.410 | 40.648 | 1:48.464 | 284.9 | 34.1% |
| [Corner Exit](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/corner-exit.mp4) | 28.574 | 39.656 | 40.696 | 1:48.926 | 281.3 | 44.33% |
| [Sprint](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/sprint.mp4) | 27.608 | 39.270 | — | off track | 287.0 | — |
| [Higher Target](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/higher-target.mp4) | 27.960 | 39.208 | 40.212 | 1:47.380 | 290.7 | 41.65% |

The LC26 starts at 5 m/s before the line. Each attempt uses the same fixed start, policy seed 1 and mean actor output on WATcloud. The timer starts at the first crossing. A clean lap requires a valid game finish and zero contact or off-track time from reset. The recordings include the approach. These are development runs on the training track. We did not use any held-out course to select a speed setting.

![Cumulative time gain or loss relative to Early Brake at each turn marker.](gaps.png)

The [split calculation](../../scripts/limit/splits.py) uses the game clocks at the start and finish. It estimates intermediate times by interpolating position at the 14 markers. Space on the horizontal axis is one marker interval. Actual distances vary.

## What we changed

We kept the [10-run dataset](../showcase/README.md#training-data), starting world model, training seed 367 and evaluation settings fixed. The camera estimates a target speed and a bend. The actor receives these estimates along with speed, turn rate and Dreamer’s recurrent state. The camera sees a crop. The world model still sees the full 64 × 64 image. At test time the car has no access to a reference line, teacher, track ID, location, lap clock or stored speed targets.

**Corner Exit** reused Early Brake’s camera. We retrained the actor for 9,500 updates. The training rule raised the bend acceleration limit from 23 to 26 m/s² and the response to speed error from 0.23 to 0.35. The actor used nearly full throttle for 44.33% of the lap, up from 34.10%. It still lost 0.462 s. The [section from T5 to T6](corner-exit/splits.json) accounted for 0.293 s of lost time against [Early Brake](../limit/d/splits.json). More throttle alone did not predict the winner.

**Sprint** retained the 11 m braking margin. We raised the fraction of teacher speed from 99.4% to 100%, the training limit on lateral acceleration from 21.5 to 24 m/s² and acceleration from 14 to 16 m/s². We refitted the camera for 11,500 updates. We also refitted the actor for 9,500 updates with a bend acceleration limit of 25 m/s² and a speed response of 0.26.

**Watch Sprint at 1:37.40.** It led Early Brake by 0.938 s after two sectors. Near the Turn 13 marker, the cars were within 0.2 km/h of each other. Both were doing about 141 km/h. By 4,680 m, Sprint was applying 76.9% brake with 98.8% left steering at 82.7 km/h. Early Brake had 99.9% throttle at 165.7 km/h. The first recorded departure appeared at 1:39.68. Sprint spent 0.434 s off track with no wall contact. [Matched samples](turn-13.json) show when they diverged. They do not establish why the actor lost control. Sprint’s [engine audio is approximate](../../scripts/showcase/AUDIO.md#approximate-replay-in-v07). The largest speed discrepancy in the sound replay was 0.0042 km/h.

**Higher Target** was a separate follow-up after Corner Exit. We [calibrated one output](../../scripts/limit/calibrate.py) of Early Brake’s camera. We used no new examples or gradient updates. The new target in m/s is `20 + 1.04 × (old target − 20)`. A 72 km/h target stays at 72. A 252 km/h target becomes 259.2. Targets below 72 decrease slightly. This formula applies to every frame. It changes the input to the learned actor. It cannot force a particular pedal command or guarantee a 4% increase in speed. We verified the original actor, projection, world model and bend output. Higher Target’s reconstructed sound differed from the recorded speed by less than 0.00008 km/h. See the [sound checks](../../scripts/showcase/AUDIO.md#approximate-replay-in-v07).

## Reproduce and inspect

- [Initial two profiles](plan.json) · [Training checks](training.json) · [Calibration record](calibration.json) · [Teacher and reference sources](../showcase/README.md#training-data)
- [Corner Exit audit](corner-exit/audit.json) · [Sprint audit](sprint/audit.json) · [Higher Target audit](higher-target/audit.json) · [Film hashes](videos.json)
- [Refit instructions](../../scripts/distill/fit.md) · [Engine reconstruction](../../scripts/showcase/AUDIO.md) · [Credits](../showcase/README.md#credits)

To apply the calibrated output to a trusted original Early Brake fit, run `PYTHONPATH=python:. python scripts/limit/calibrate.py EARLY_BRAKE_FOLDER NEW_FOLDER`. This specific calibration verifies the original checkpoint and rejects other weights. It accepts a directory containing the camera and actor runs. A fresh fit needs separate validation.

Use Python 3.11 or newer from the repository root. The public checks validate consistency. They require no private weights or GPU. Add the directory of eight v0.7 MP4s to the last command to check file hashes.

```sh
python3 scripts/limit/verify.py
python3 scripts/transfer6/results.py
python3 scripts/showcase/results.py
```

The original per-step recordings and weights stay private. During evaluation we checked source archives, checkpoint identity, native lap clocks, camera frames, assistance flags and exact replay. These checks establish which driver produced the recorded actions. They do not predict how often it will finish with different starts or on unfamiliar circuits.
