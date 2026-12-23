# Replaying a camera fault

The release clip shows one event from three scored runs. Each column follows its own car at the same time since reset. The large views stay clear so you can see the road. The small views show the recreated 64×64 camera feeds before each driver responds. The alert indicator comes from the detector in the scored run. Original logs the alert but ignores it.

At step `i`, the speed is measured before the driver asks for the displayed steering and pedal values. Right steering and throttle are positive. Left steering and braking are negative. The game applies the commands through its normal assists for 20 physics ticks. Each frame covers 40 ms. If a run ends, its final image stays on screen and a message replaces the controls.

The replay uses the recorded commands. It runs no model and contributes no new trial. The camera pixels can differ between graphics processors. The [LC26 sound](../../showcase/AUDIO.md) comes from replaying one named car. It uses Memory repair when that run covers the clip and Simple fallback otherwise.

## Render from archived logs

Use the project environment with PyAV, Pillow, NumPy, Node, Chrome, FFmpeg and ffprobe. Set `CHROME` if the browser is outside the standard macOS location. Use a new output directory. Each trial needs `<seed>-<case>-<arm>/result.json` and `trace.jsonl.gz` under the same root. The public score table alone cannot reconstruct a drive.

The [release record](../../../evidence/robust10/film.json) identifies fit 367, case 7 and the second event. The event blocks rows 16 through 31 for 640 ms. The default interval starts 55 frames before that event and lasts 175 frames. Set the input and output directories, then run this command from the repository root.

```sh
PYTHONPATH=python:. python -m scripts.robust10.film.render \
  --trials "$TRIALS" --out "$OUT" --seed 367 --case 7 --event 2
```

The renderer checks the full trace against its score and the frozen plan. It checks speed, turn rate, position and orientation at every step from reset. It stops if any difference reaches 0.00001 in m/s, rad/s, metres or quaternion distance. It checks each final video pane against the matching replay frame at reduced resolution and verifies audio timing and stream identity. `film.json` records the source hashes, the half-open interval `[start, end)`, the sound source and the output checks. The other working files include private logs. Publish only the finished MP4, the poster and the review record.
