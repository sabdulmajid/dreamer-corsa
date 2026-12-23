# What happened when the models drove?

[Research questions](../../docs/STUDIES.md) · [Test plan](plan.json) · [All 45 attempts](results.json) · [Run the drivers](../../scripts/memory9/README.md)

Each actor drove the LC26 from a fixed start in headless Chrome. It saw the next image and motion readings that its own actions produced. We used the same three fitting seeds on all five familiar circuits. There were no practice laps or result-based retries.

## Clean finishes and progress

A clean finish requires a valid native lap with three sectors, continuous progress, no wall contact and no time off the road. Distance starts at the timing line. We subtract the approach, cap progress at one lap and count a failure before the line as 0%. We include failed attempts in the mean. Each road and fitting seed has equal weight.

| Input to the actor | Clean finishes | Mean timed distance | Collisions |
| --- | ---: | ---: | ---: |
| Road and motion only | 3/15 | 26.239% | 12 |
| Dreamer reset each step | 3/15 | 26.239% | 12 |
| Dreamer with history | 3/15 | 26.240% | 12 |

## RISE Short

These are simulation diagnostics. The original game supplied the times. We did not retain video, so these attempts do not enter the [filmed lap comparison](../speed8/README.md). All use the original camera target, with no speed increase.

| Input to the actor | Fit 367 | Fit 368 | Fit 369 |
| --- | ---: | ---: | ---: |
| Road and motion only | 1:48.512 | 1:48.608 | 1:48.654 |
| Dreamer reset each step | 1:48.484 | 1:48.740 | 1:48.602 |
| Dreamer with history | 1:48.406 | 1:48.614 | 1:48.372 |

Across three fits, the mean times were 1:48.591 using road and motion alone, 1:48.609 with Dreamer reset and 1:48.464 with history. The mean difference between the last two was 0.145 s. Each fit drove only once per circuit.

## Generated circuits

Each cell shows the mean percentage of the timed lap completed across three fits. We disabled road-edge guidance for all three variants to isolate the inputs of the learned actor. The [earlier road-edge comparison](../transfer/README.md) used a different controller.

| Circuit | Road and motion only | Dreamer reset each step | Dreamer with history |
| --- | ---: | ---: | ---: |
| Arc Park | 10.051% | 10.049% | 10.054% |
| Switchback | 8.674% | 8.675% | 8.671% |
| North Loop | 6.211% | 6.209% | 6.216% |
| South Loop | 6.259% | 6.264% | 6.257% |

The training and test labels in the track metadata refer to the original circuit study. We already knew the results on all four layouts before choosing this comparison. These trials cannot establish generalization to new circuits.

## Reproduction and limits

- [Protocol](https://github.com/sabdulmajid/dreamer-corsa/commit/a0dc3a0be4ba4b0aa62d4ec98201d18e10ade1bc) and [driver code](https://github.com/sabdulmajid/dreamer-corsa/commit/d654cf8fada396564b7766869ffd6792ffdea97e). The replay and driving studies use [the same nine fits](../memory9/replay.json). The game and policy seeds stay at 1. The initial speed is 5 m/s. The 6,500-command limit allows 260 seconds of simulated driving.
- A 64 × 64 RGB image from the TV pod, speed and yaw rate supply the observations. The actor requests steering and a signed pedal 25 times per simulated second. Each command covers 20 physics ticks. The game uses its semi-pro preset with automatic gears and clutch. No teacher, autopilot, human input or automatic recovery can drive the car.
- The runs used an Apple M2 with the High graphics preset. The existing North and South test harness encoded frames in memory and discarded the packets. We kept no films. These records do not measure inference speed or real-time performance.
- The [local audit](../../scripts/closed9/verify.py) checked the private state and command traces against game clocks, applied controls, finish conditions and reset settings. It recorded the hash of each trace. Run `python3 scripts/closed9/verify.py` to check that all 45 public rows match the planned conditions, clocks, track lengths and weight hashes, and to recompute the totals. Full frame-by-frame replay requires the original sensor stream. The simulations can vary between runs.
