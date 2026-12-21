# Can one LC26 driver handle both kinds of circuit?

**The RISE speed adjustment hit the wall on all four generated roads. Road-edge guidance left RISE before the timing line.** These five additional attempts complete the original comparison. All three settings share Dreamer’s world model and control policy. The camera estimates and speed targets differ.

[Driver architecture](../../docs/MODEL.md) · [RISE lap comparisons](../speed/README.md) · [Original transfer test and films](../transfer/README.md)

## Three settings on the same five circuits

Lap times are minutes and seconds. Distances show valid on-road progress after the timing line, excluding the approach. A failed attempt has no lap time.

| Circuit | RISE baseline | RISE speed adjustment | Road-edge guidance |
| --- | ---: | ---: | ---: |
| RISE Short | 1:48.464 | **1:47.380** | Off track before start |
| Arc Park | Collision at 272.2 m | Collision at 272.2 m | **1:34.910** |
| Switchback | Collision at 192.9 m | Collision at 192.9 m | **1:20.512** |
| North Loop | Collision at 167.3 m | Collision at 167.4 m | **1:35.268** |
| South Loop | Collision at 179.9 m | Collision at 179.9 m | **1:40.386** |

In a [separate follow-up on the four known roads](pace/README.md), increasing the road-edge cruise target by 2 m/s saved 5.254–6.322 seconds per lap. The table preserves the original attempts.

The [adjusted driver](roads.json) reached 192.5 km/h on North Loop and 196.5 km/h on South Loop. The baseline reached 188.1 and 192.5 km/h. Progress changed by less than 0.2 m on either course. Extra speed did not get the car past the first bend.

On [RISE](rise.json), road-edge guidance crossed the track boundary during the approach. The game stopped the attempt after 5.28 simulated seconds. It recorded 87.623 m of valid progress from reset and 0.406 s off track. Its detector looks for asphalt between green shoulders. RISE differs visually from the generated circuits. The run alone cannot identify which feature caused the departure.

## How to read the comparison

- The original visual driver learned from RISE. Road-edge guidance used two additional training roads, Arc Park and Switchback. North Loop and South Loop were held out for the [original first attempts](../transfer/README.md#test-results). The follow-up uses known layouts. No training took place during these drives.
- Each new attempt used the same 5 m/s reset, seed 1, LC26, 64 × 64 onboard camera and 25 decisions per simulated second. Native physics ran at 500 Hz. The teacher, autopilot, human controls and automatic recovery were disabled.
- The five new attempts ran locally with CPU inference and hardware-rendered Chrome. The earlier RISE laps used a WATcloud RTX 3090. This is a fixed-start comparison across recorded attempts. It cannot establish reliability across devices, seeds or starts.
- The [four generated-road records](roads.json) and [RISE record](rise.json) include hashes, simulator timing, contacts and replay checks. The local checkout included the new evaluation code. Checkpoint identity, the extra camera calibration and source hashes identify the drivers. We recorded full video for North Loop, South Loop and RISE. The two training-road runs retained observations and controls only.

For the other ten cells, see the [baseline](../limit/README.md) and [speed-adjusted](../speed/README.md) RISE laps, [Arc Park baseline](../variants/generated-pace-d-0-audit.json), [Switchback baseline](../variants/generated-pace-d-1-audit.json), [Arc Park road edges](../transfer/arc-park-audit.json), [Switchback road edges](../transfer/switchback-audit.json) and [four initial tests](../transfer/results.json).

## Check the evidence

Run `python3 scripts/matrix8/results.py` from the repository root. It checks the public records with standard Python. During the five drives the simulator applied 1,036 commands over 20,720 physics ticks. Replaying saved observations reproduced every control, including five additional outputs at terminal observations. Those last five outputs never reached the car.

The [RISE evaluation](../../scripts/matrix8/rise.py) and [generated-road evaluation](../../scripts/matrix8/roads.py) require the corresponding original local training folders. Checking the public records does not run a new drive.
