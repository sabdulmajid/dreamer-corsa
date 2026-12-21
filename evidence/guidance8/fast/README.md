# One driver with faster speed settings

**All five drives finished cleanly and beat the original selector’s times.** This was one repeat per previously used circuit. We [published the plan](https://github.com/sabdulmajid/dreamer-corsa/commit/8e0a144fe0232e156e22e711b8f0741759b8d293) before the drives. We kept the [camera selector](../README.md), Dreamer state model and steering and pedal policy fixed. We did no further training.

- The learned camera used [1.08 instead of 1.04](../../speed8/README.md) to scale its target speed relative to 72 km/h.
- Road-edge guidance used [31.85 instead of 29.85 m/s](../../matrix8/pace/README.md) as the starting target before slowing for bends.

| Circuit | Camera method | [Original](../results.json) | [Faster settings](results.json) | Time saved | Peak km/h |
| --- | --- | ---: | ---: | ---: | ---: |
| RISE Short | Learned | 1:47.056 | 1:46.544 | 0.512 s | 295.16 |
| Arc Park | Road edges | 1:34.914 | 1:28.896 | 6.018 s | 114.15 |
| Switchback | Road edges | 1:20.512 | 1:15.264 | 5.248 s | 114.16 |
| North Loop | Road edges | 1:35.268 | 1:29.150 | 6.118 s | 114.15 |
| South Loop | Road edges | 1:40.386 | 1:34.062 | 6.324 s | 114.15 |

These **unfilmed CPU timings** come from the public runner in headless Chrome. Each drive used LibreCorsa’s LC26, seed 1 and a 5 m/s start. The game clock excludes the approach. Peak speed includes it. A clean finish requires a valid game lap and zero wall contact or time off track from reset.

The 16 speed weights calculated from the public archive match the [1.08 GPU calibration](../../speed8/calibrations.json) exactly. The [filmed 1:46.518 RISE run](../../speed8/README.md) used a separate GPU session with the learned camera fixed. The RISE time in this table comes from the CPU repeat with automatic selection.

As in the first trial, the first picture selected the method for the whole drive. There were no switches. The selector reads only picture data and its previous score and choice. A familiar road style can still identify a circuit family. North and South were [originally held out](../../transfer/README.md). We already knew their earlier results when we chose these settings. This comparison measures speed on known roads.

## Repeat the check

After [setup](../../../README.md), use the same driver for all five attempts.

```sh
make evaluate DRIVER_ARGS="--driver adaptive-fast"
for road in arc-park switchback north south
do
  make roads DRIVER_ARGS="--road $road --driver adaptive-fast"
done
python3 scripts/guidance8/verify.py --fast
```

The final command checks these public summaries and their source files. To verify the original local control logs, add `--runs` and the five original run directories in table order. Fresh runs can differ with the renderer and hardware.
