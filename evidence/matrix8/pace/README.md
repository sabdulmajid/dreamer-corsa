# Could the LC26 take the same bends faster?

**The same driver saved 5.254 to 6.322 seconds per lap on four known roads.** We increased its cruise target by 2 m/s. All four laps finished with zero time off track and zero wall contact. We did no new training.

[Watch North Loop with sound](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.8.0/north-loop-faster.mp4) · [Watch the original lap](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/north-loop-road-edges.mp4) · [Compare all five circuits](../README.md)

| Circuit | Use | Original lap | Higher target | Time saved | New peak speed |
| --- | --- | ---: | ---: | ---: | ---: |
| Arc Park | Training | [1:34.910](../../transfer/arc-park-audit.json) | 1:28.896 | 6.014 s | 114.15 km/h |
| Switchback | Training | [1:20.512](../../transfer/switchback-audit.json) | 1:15.258 | 5.254 s | 114.16 km/h |
| North Loop | Repeat | [1:35.268](../../transfer/results.json) | 1:29.150 | 6.118 s | 114.15 km/h |
| South Loop | Repeat | [1:40.386](../../transfer/results.json) | 1:34.064 | 6.322 s | 114.15 km/h |

The game measures each lap from one crossing of the timing line to the next. Peak speed includes the approach. On North Loop, the film starts at reset and lasts 93.28 seconds. The timed lap takes 89.15 seconds.

## What changed

The [camera code](../../../scripts/transfer6/camera.py) estimates the bend from the road edges. The driver receives a target speed that decreases as the bend gets sharper. We changed only the starting value in that rule, from 29.85 to 31.85 m/s. On a straight with zero estimated bend, the target rises from 107.46 to 114.66 km/h. The rule still limits its request to 21–32 m/s. The policy decides how far to press the pedals. That limit applies to the request, so it cannot establish the car’s top speed.

The same Dreamer world model, steering and pedal policy, camera fit and saved weights ran in all four trials. The teacher was off. Each run started at 5 m/s with seed 1. The simulator applied one command every 40 milliseconds.

## What this shows

We [published the plan](https://github.com/sabdulmajid/dreamer-corsa/commit/d7c1a7f) before these trials. We required faster, clean laps on **both** training roads. After [both passed](development.json), we [fixed the settings](https://github.com/sabdulmajid/dreamer-corsa/commit/7c2aec6) and ran [one attempt on each remaining road](repeats.json).

North Loop and South Loop had already been used in the [original transfer test](../../transfer/README.md). The repeats show a speed improvement on those layouts. They cannot establish reliability on new roads or prove an optimal lap. We did not test this change on RISE, where the original road-edge driver [left the road before the line](../README.md).

## Verify the records

The simulator applied 9,283 commands across 185,660 physics steps. Replaying the saved observations reproduced every command and the four additional outputs at the end of each run. The final outputs never reached the car.

The [film report](film.json) covers 2,332 frames at 25 frames per second. We added telemetry outside the camera view. We generated stereo engine audio by replaying the recorded controls through LibreCorsa. The replay matched recorded speed and turn rate to within 0.00001 m/s and 0.00001 rad/s.

Run the first command from the repository root to check the public records with Python. The second also checks the downloaded film against its recorded hash.

```sh
python3 scripts/matrix8/pace_results.py
python3 scripts/matrix8/pace_results.py --video north-loop-faster.mp4
```

The [trial launcher](../../../scripts/matrix8/pace.py) needs the original training checkpoint and circuit folders. The [film builder](../../../scripts/matrix8/film.py) needs the original camera recording, telemetry and replay audio. The public checks use only the summary records and optional film.
