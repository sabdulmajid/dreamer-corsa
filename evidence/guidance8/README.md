# Choosing the camera method from pixels

The [earlier trials](../matrix8/README.md) showed why the driver needed a choice. The camera network worked on RISE. The road-edge method worked on the generated roads. Here one fixed driver chooses from the picture alone. Both methods send a bend and a target speed to the same [Dreamer actor](../../docs/MODEL.md). No weights changed.

[Repeat the same selection rule with faster speed targets](fast/README.md)

## Development timing check

One fixed driver completed all five attempts with zero off-track or contact time. It selected the learned camera on RISE and road edges on the four generated circuits. **The first picture determined the choice for each entire drive.** The selector made zero changes during the drives. This test shows that one configuration can cover both road styles. It leaves open whether the driver can handle a change of surface or lighting within a lap.

| Circuit | Prior use | Applied controls | Camera method | Game clock | Peak km/h |
| --- | --- | ---: | --- | ---: | ---: |
| RISE Short | Development | 2,830 | Learned | 1:47.056 | 290.97 |
| Arc Park | Development | 2,624 | Edges | 1:34.914 | 107.29 |
| Switchback | Development | 2,155 | Edges | 1:20.512 | 107.29 |
| North Loop | Repeat | 2,486 | Edges | 1:35.268 | 107.29 |
| South Loop | Repeat | 2,631 | Edges | 1:40.386 | 107.28 |

The [five game reports](results.json) are **unfilmed development runs**. Each used one fixed start and seed 1. Headless Chrome ran LibreCorsa’s LC26. Python ran the driver on the CPU. The game clock excludes the approach. Peak speed includes it. The generated-road runner also checks the final picture without applying another command. That accounts for one extra picture per generated road in the report.

The game advances by 40 ms per control command. On RISE, the median decision took 3.29 ms. The full cycle to the next observation took 41.96 ms at the median. We excluded the first step for compilation. The simulation can wait for each decision, so this result does not establish reliable real-time operation.

These roads had previous results. We selected thresholds on development pictures only. North and South use a familiar road style and were already tested in the [original transfer study](../transfer/README.md). A camera rule can recognize the visual style even without an explicit track ID. The original study remains the test on new layouts. The [faster edge setting](../matrix8/pace/README.md) is a separate experiment.

## What the driver checks

The [selection rule](../../scripts/guidance8/camera.py) looks for grey pavement with green shoulders. It uses three rows of the 64 × 64 onboard image. The [existing edge detector](../../scripts/transfer6/camera.py) estimates the centre of the road on each row. We count how many pixels look like pavement inside the estimated edges and how many look green just outside. The lower fraction is the score. For example, 98% pavement and 70% green gives 0.70.

The first picture sets the initial score. Each new picture moves the score 2% of the way toward the new measurement. At 0.90 or above, the driver uses road edges with a cruise setting of 29.85 m/s. At 0.40 or below, it uses the learned camera with the [1.04 speed adjustment](../speed/README.md). Between those thresholds it keeps the previous choice, starting with the learned camera. This reduces the risk of switching when a kerb briefly hides the grass.

The selector never reads a circuit name, position, map, clock or teacher command. The actor still uses speed, turn rate and a recurrent state. The recurrent state carries information from previous pictures and applied controls across both methods.

## How we chose the rule

We used eight existing recordings from the three development roads. Together they contain 20,419 pictures before control decisions.

| Road | Recordings | Pictures | Selected method |
| --- | --- | ---: | --- |
| RISE Short | [Motion 02–04](../pace/high-speed-data.json) and the [speed adjustment run](../speed/higher-target/audit.json) | 10,277 | Learned camera |
| Arc Park | [Reference](../transfer/calibration.training.json) and [edge run](../transfer/arc-park-audit.json) | 5,607 | Road edges |
| Switchback | [Reference](../transfer/calibration.training.json) and [edge run](../transfer/switchback-audit.json) | 4,535 | Road edges |

A single RISE frame scored as high as 0.958. After smoothing, the score stayed below 0.682 on RISE. All four generated-road recordings started at 1.0 and stayed above 0.426 after smoothing. We chose the thresholds using these recordings. The selection stayed constant throughout each recording.

For the last run on each development road, we also fed identical observations and previous commands to the original and combined drivers on CPU. All 7,617 steering and pedal pairs matched exactly. This checks the implementation. A replay alone cannot establish that the driver can finish a lap.

- [Development results and source hashes](development.json)
- [Replay code](../../scripts/guidance8/development.py) for the original local recordings. The public release contains the inference weights and meshes. It omits the raw training recordings.
- [Frozen plan](plan.json) at [commit `1f00c47`](https://github.com/sabdulmajid/dreamer-corsa/commit/1f00c4762b54d816a651f0c76eda87ccddc54c60).

## Repeat a drive

From a recursive checkout with the [local runner](../../README.md), run the same CPU driver on each road. The runner chooses the circuit. The driver sees the onboard picture and motion sensors.

```sh
make setup
make evaluate DRIVER_ARGS="--driver adaptive"
for road in arc-park switchback north south
do
  make roads DRIVER_ARGS="--road $road --driver adaptive"
done
python3 scripts/guidance8/verify.py
```

Each drive saves a new `runs/` directory with the game result and per-step steering, pedal and speed log. The last command checks the public summaries, source hashes, camera counts and timing. It does not run the simulator. Use `--runs` with the original five local run directories in table order to check every command and log hash. The full logs stay local. Fresh runs can differ with the renderer and hardware.
