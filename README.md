# Dreamer Corsa

We taught a simulated race car to drive from a **64 × 64 camera image, speed and turn rate**. It learned from a controller that knows the circuit. The learned driver uses DreamerV3’s memory and a separate road network to steer, accelerate and brake in [LibreCorsa](https://github.com/librecorsa/librecorsa).

**[Explore 132 drives](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.0.0/Dreamer-Corsa.html)** · [Watch the comparison with sound](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.0.0/camera-faults.mp4) · [Read the four-page report](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.0.0/Dreamer-Corsa-study.pdf) · [How the model works](docs/MODEL.md)

## Can a faster driver still finish?

[![The LC26 completes RISE Short in 1:42.184. Click to watch the full recorded driver view with engine sound.](docs/media/recovery-finish.png)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.1.0-alpha.2/RISE-recovery.mp4)

**Three starts, three clean times under 1:45.642.** The new driver ran 1:42.184, 1:42.440 and 1:42.362 on RISE Short, its training circuit. The original driver finished one of those three starts. We kept the world model and cameras fixed, then retrained the driving policy to correct steering and speed when the car strayed from the racing line.

We also tested two circuits that neither training nor model selection used. Both drivers finished both. The new driver made smaller control changes but took about half a second longer on each. It used visible road edges throughout those runs.

[Watch the fastest lap with sound](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.1.0-alpha.2/RISE-recovery.mp4) · [Run the new driver](scripts/policy13/README.md#run-the-selected-policy) · [Check the lap times and recovery test](evidence/policy13/README.md)

## Can memory help when the camera fails?

[![Three LC26 drivers at the same bend during a camera fault. Select for the replay.](docs/media/camera-faults.png)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.0.0/camera-faults.mp4)

*Case 7, fit 367. A black band covers the road for 0.64 s. The small views recreate the damaged input. The large views and engine sound come from [replaying the recorded commands](scripts/robust10/film/README.md).*

**The simple fallback finished 22 of 30 trials with camera faults. Memory repair finished 17.** The fallback finished every trial that Memory repair finished, plus five more. On their 17 shared finishes, Memory repair was faster in 13, with a median advantage of **0.098 s**.

A recorded lap suggested a different result. We hid the camera image for 0.32 s at a time. Each trained policy missed **one of 42** braking commands with Memory repair and **seven of 42** with the fallback. In live driving, each command changes the next view.

| Response | Valid laps with camera faults |
| --- | ---: |
| Original, use the damaged image | 10/30 |
| Simple fallback, hold the image and cut throttle | 22/30 |
| Basic repair, predict from the last road and motion readings | 17/30 |
| Memory repair, add Dreamer’s recent history to the prediction | 17/30 |

We ran ten fault schedules with three trained policies on RISE Short, the training circuit. All 12 clean controls finished. In 11 pairs, commands differed before the first fault. The fallback still led **13 to 9** in the other 19 pairs. [See the training data, limits and failure analysis](docs/ROBUSTNESS.md) · [Inspect every run](evidence/robust10/README.md) · [Earlier memory tests](docs/STUDIES.md)

## Run the driver

Run `make results` with Python 3.11 and Make to check the comparison without installing the game. The [interactive viewer](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.0.0/Dreamer-Corsa.html) opens locally in a browser. Only the films and external links need internet access.

To drive, use Git, Make, Python 3.11, Node.js 24 with npm and Chrome with hardware acceleration. We tested the local driver on an Apple M2 Mac.

```sh
git clone --recurse-submodules https://github.com/sabdulmajid/dreamer-corsa.git
cd dreamer-corsa
make setup
make demo
```

`make demo` opens LibreCorsa and starts the LC26. Use `make evaluate` for a headless RISE run or `make roads` for North Loop. Run [`make forecast`](scripts/driver/predict.md) to compare predictions with the next 32 game frames. The demo uses 1.04. The earlier fast driver used `--driver gain-1.12`. The [new policy](scripts/policy13/README.md#run-the-selected-policy) runs separately. Try `make demo DRIVER_ARGS="--driver adaptive-fast"` for the [same driver on all five circuits](evidence/guidance8/fast/README.md).

Use [`make duel`](scripts/robust10/README.md) to run the fallback and Memory repair on the schedule in the film. This starts two headless games. Your result can differ from the WATcloud runs. Use `make compare` to test the older drivers or `make probe` to inspect the road estimate for a black frame.

[Setup and controls](scripts/driver/README.md) · [Download weights and circuits](https://github.com/sabdulmajid/dreamer-corsa/releases/tag/v1.0.0) · [Local timing](evidence/demo/README.md)

## What did the driver learn?

1. **Predict motion.** DreamerV3 learned to predict future images and motion from LC26 recordings. We adapted its world model with three fast laps by a controller fitted to RISE.
2. **Read the road.** We used ten RISE recordings, including recovery manoeuvres, to teach a second network to estimate the bend and target speed from pixels.
3. **Choose controls.** We trained a driving policy to imitate the controller and follow steering and speed corrections. Every 40 ms of simulated time it combines Dreamer’s memory with the road estimate to request steering and either throttle or brake.

The game runs the physics. The driver gets no position, lap clock, map or teacher command. It chooses one command at a time. We test Dreamer’s image and motion predictions separately. At one hairpin, [braking less](evidence/forecast8/README.md) left the car 10.52 km/h faster after 0.32 s. Dreamer predicted 7.49 km/h more. At 1.28 s it predicted the wrong direction.

**[Follow one decision through the model](docs/MODEL.md)** · [Training data and updates](docs/MODEL.md#what-the-driver-learned) · [Train from new recordings](scripts/distill/fit.md)

## What changed after the first camera test?

We first taught a camera network to predict the instructor’s path 8, 16 and 32 metres ahead. With the original driving policy, the car finished **0 of 3** starts. It gained 1.55 s on average over the first 3 km, a distance we chose after the failures. Both drivers collided on both test circuits in that study. The later tests above used two different circuits.

We then trained the policy on recorded commands and corrections for earlier driving mistakes. **The retrained policy alone still left the road.** On a separate development start, combining 40% of its commands with 60% of the original driver’s commands gave a clean lap. We fixed that setting before the scored runs.

[Original 1:45.766 film](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.8.1/rise-1.12-gpu.mp4) · [Watch the Turn 13 spin](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.1.0-alpha.1/RISE-Short-turn13.mp4) · [Camera study and previous best](evidence/line12/README.md) · [Control smoothing](evidence/smooth11/README.md) · [All earlier films](evidence/showcase/README.md)

## Where did the driver fail?

The original 1.12 driver that ran 1:45.766 on the GPU [failed on the Mac](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.8.0/rise-1.12.mp4). The car left the road after Turn 13. A previous unfilmed check finished. [Why the two runs matter](evidence/speed8/README.md#why-keep-the-112-failure)


[![Balanced on the left stays on track. Attack on the right accelerates between bends and runs wide.](docs/media/south-hairpin.gif)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/turn-seven.mp4)

In an earlier Turn 7 comparison at 3,400 m, Attack used 99.7% throttle at 119.6 km/h. Balanced used 1.7% at 104.2 km/h. Attack ran wide about 27 m later. The cars also took different lines. [Watch nine seconds of telemetry](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/turn-seven.mp4) or [inspect the readings](evidence/limit/corner.json).

## Does it transfer?

[![Arc Park and Switchback supplied training data. North Loop and South Loop were held out.](evidence/transfer/layouts.png)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/new-roads.mp4)

We used two generated circuits, Arc Park and Switchback, to fit **road-edge guidance** (*Road Edges* in the films). It uses the boundary between grass and asphalt to estimate bends and sets lower speed targets. It shares the RISE baseline’s world model and driving policy.

| First attempt | RISE baseline | Road-edge guidance |
| --- | ---: | ---: |
| North Loop | [Collision after 167 m](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/north-loop-early-brake.mp4) | [**1:35.268**](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/north-loop-road-edges.mp4) |
| South Loop | [Collision after 180 m](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/south-loop-early-brake.mp4) | [**1:40.386**](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/south-loop-road-edges.mp4) |

The [full comparison](evidence/matrix8/README.md) shows the opposite failure too. Road-edge guidance left RISE before the start line. We then [used the camera image to choose the method](evidence/guidance8/README.md). The first image selected the method for the whole drive.

We combined the 1.08 camera with [a 2 m/s increase in the road-edge cruise target](evidence/matrix8/pace/README.md). [One fixed driver finished all five circuits](evidence/guidance8/fast/README.md). It saved 0.512 s on RISE and 5.248–6.324 s on the other roads against the original automatic selector. These were unfilmed repeats on familiar layouts.

## Check the results

Run `make check` with Python 3.11 to check the public records without starting the game. A fresh drive can differ from the films. The [public weights](scripts/driver/export_report.md) support driving and prediction. Exact replay of historical inputs requires the private per-step recordings.

[Earlier RISE attempts](evidence/speed/README.md) · [Camera resolution](evidence/resolution/README.md) · [Build a circuit](docs/VARIANTS.md) · [Game interface](docs/ACTUAL_GAME.md) · [Earlier studies](docs/HISTORY.md)

## Source and licenses

The [game fork](https://github.com/sabdulmajid/librecorsa) is pinned to [`9106693`](https://github.com/sabdulmajid/librecorsa/tree/910669354127b71c3905c8cae0d31aefb695532a), based on upstream [`db2ae4b`](https://github.com/librecorsa/librecorsa/tree/db2ae4b0a8c8fd25ee3ecc0c6f17a64ff29a2580). DreamerV3 source is pinned to [`e01491f`](https://github.com/danijar/dreamerv3/tree/e01491fad6434b2245a3b8ca201dd7faedcc458c). This independent research project uses the original game and Dreamer code under their respective licenses.

Project integration code uses AGPL-3.0-or-later. Retain upstream copyright and license notices. Dreamer retains its MIT license. Original generated track assets have their own explicit license. Vehicle physics data retains its upstream provenance. The LC26 and RISE ship with the game. The [earlier tests on official venues](evidence/distill/README.md#can-it-drive-a-new-circuit) require separate hosted assets.

RISE Motordrome by Alp Yalay (LibreCorsa), [https://librecorsa.org](https://librecorsa.org). [Circuit license](https://github.com/sabdulmajid/librecorsa/blob/910669354127b71c3905c8cae0d31aefb695532a/public/tracks/rwanda_official/LICENSE.md) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). We used the unmodified short layout.

[Vehicle, circuit and sound credits](evidence/showcase/README.md#credits)
