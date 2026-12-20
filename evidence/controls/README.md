# Does lowering the target speed suffice?

We kept the original Early Brake bend estimate and substituted the [Road Edges speed rule](../../scripts/transfer6/camera.py). The same frozen Dreamer actor still chooses every steering and pedal command. This isolates one change to the camera output on two **training roads**. We used the same game, checkpoint, 5 m/s start and policy seed in both pilots.

**Both slower runs ended in collisions.** Their valid progress changed by less than 2 m from Early Brake. Road Edges completed both training roads with almost the same peak speeds as the speed-only control.

| Training road | Driver | Valid distance from reset | Valid distance after start line | Peak speed | End |
| --- | --- | ---: | ---: | ---: | --- |
| Arc Park | [Early Brake](../variants/generated-pace-d-0-audit.json) | 527.2 m | 272.2 m | 188.16 km/h | Collision |
| Arc Park | [Speed only](arc-park-audit.json) | 528.9 m | 273.9 m | 107.22 km/h | Collision |
| Arc Park | [Road Edges](../transfer/arc-park-audit.json) | 2,961.8 m | 2,706.5 m | 107.29 km/h | Finish |
| Switchback | [Early Brake](../variants/generated-pace-d-1-audit.json) | 317.9 m | 192.9 m | 194.09 km/h | Collision |
| Switchback | [Speed only](switchback-audit.json) | 317.1 m | 192.1 m | 107.11 km/h | Collision |
| Switchback | [Road Edges](../transfer/switchback-audit.json) | 2,352.3 m | 2,227.2 m | 107.29 km/h | Finish |

Only the distance from reset includes the approach. Peak speed includes the approach. Each cell is one attempt. The speed-only and Road Edges pilots have sensor logs and exact replays. They have no spectator video. We did not run the speed-only control on the test circuits.

## What changed

The [control](../../scripts/controls/speed_only.py) retains both the original camera crop and its signed curvature estimate. Only the requested speed changes. Start at the median speed from the two reference runs plus 5 m/s. Subtract 4 m/s per 0.01/m of estimated curvature magnitude. Limit the target to 21–32 m/s. The driver can exceed its target. Two different bend estimates can produce different target speeds under this same rule.

The wrapper applies during this process only. We checked the [frozen source, checkpoint and calibration](../transfer/freeze.json) before driving and replaying. The [protocol](protocol.json) records the wrapper hash and input profile. Teacher commands, recovery assistance, autopilot, human steering and reward signals were disabled. All 805 commands matched a fresh policy replay on [Arc Park](arc-park-replay.json) and [Switchback](switchback-replay.json).

## Repeat with the local archive

Use the [Road Edges environment](../../scripts/transfer6/README.md). Supply the original Early Brake learner, the private calibration and a folder with both training layouts. A fresh calibration or checkpoint will fail the identity check.

```sh
for road in arc-park switchback; do
  python scripts/controls/speed_only.py "$actor" "$calibration" "$courses" "$out" "$road" || exit 1
  python scripts/controls/speed_only.py "$actor" "$calibration" "$courses" "$out" "$road" --verify || exit 1
done
```
