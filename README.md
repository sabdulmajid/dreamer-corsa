# Dreamer Corsa

**Can a race car learn when to brake without a map?** We built a driver for [LibreCorsa’s LC26](https://github.com/librecorsa/librecorsa) that sees a 64 × 64 camera image, speed and turn rate. It learns from a faster controller that knows one circuit.

**[Download the interactive viewer](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.9.0/Dreamer-Corsa.html)** · [Watch RISE Short with sound](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.8.1/rise-1.12-gpu.mp4) · [Predicted vs. actual](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/forecast.mp4) · [All films](evidence/showcase/README.md)

[![LibreCorsa LC26 crosses the finish line in 1:45.766. Select for the continuous lap with engine sound.](docs/media/rise-finish.png)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.8.1/rise-1.12-gpu.mp4)

- **Speed.** On RISE Short, the training circuit, the camera driver improved from 2:10.354 to **1:45.766** across several versions on the GPU. It reached **290.7 km/h**. [Sector times and comparison](evidence/speed8/README.md)
- **Unfamiliar turns.** The original RISE baseline crashed on both new layouts. A version that reads road edges and requests lower speeds [finished both on its first try](evidence/transfer/README.md). Both roads shared the same visual style as the training roads.

## When the camera goes black

We trained three versions of the driver three times each to test how much Dreamer’s memory helps. On one recorded drive, **every driver missed all 42 braking commands** during short camera blackouts. Each requested nearly full throttle. Yet the average pedal error fell.

We changed one input at a time. Replacing only the road network’s speed estimate with its value on a black image cut braking from 41–42 requests to 4 per driver. The car followed the recorded path in this test.

In 45 separate game runs, all nine drivers finished RISE. Keeping Dreamer’s memory saved 0.145 s on average over resetting it each frame. Without road-edge guidance all 36 attempts on the four generated roads ended in collisions. [See the input tests and all 45 drives](docs/STUDIES.md) · [Check the pedal forecasts](evidence/action9/README.md)

## Run the driver

Use Git, Make, Python 3.11, Node.js 24 with npm and Chrome with hardware acceleration. We tested the local driver on an Apple M2 Mac.

```sh
git clone --recurse-submodules https://github.com/sabdulmajid/dreamer-corsa.git
cd dreamer-corsa
make setup
make demo
```

`make demo` opens LibreCorsa and starts the LC26. Use `make evaluate` for a headless RISE run or `make roads` for North Loop. Run [`make forecast`](scripts/driver/predict.md) to compare predictions with the next 32 game frames. The demo uses 1.04. The fastest filmed run used `--driver gain-1.12`. Try `make demo DRIVER_ARGS="--driver adaptive-fast"` for the [same driver on all five circuits](evidence/guidance8/fast/README.md).

Run `make compare` to drive with and without Dreamer’s memory. Use `make probe` to see what the camera predicts for a black image. The [interactive viewer](https://github.com/sabdulmajid/dreamer-corsa/releases/tag/v0.9.0) opens locally in a browser. Only the films and external links need internet access.

[Setup and controls](scripts/driver/README.md) · [Download weights and circuits](https://github.com/sabdulmajid/dreamer-corsa/releases/tag/v0.9.0) · [Local timing](evidence/demo/README.md)

## What did the driver learn?

1. **Predict motion.** DreamerV3 learned to predict future images and motion from LC26 recordings. We adapted its world model with three fast laps by a controller fitted to RISE.
2. **Read the road.** We used ten RISE recordings, including recovery manoeuvres, to teach a second network to estimate the bend and target speed from pixels.
3. **Choose controls.** We trained a driving policy to imitate the controller and follow steering and speed corrections. Every 40 ms of simulated time it combines Dreamer’s memory with the road estimate to request steering and either throttle or brake.

The game runs the physics. The driver gets no position, lap clock, map or teacher command. It chooses one command at a time. We test future predictions separately. At one hairpin, [braking less](evidence/forecast8/README.md) left the car 10.52 km/h faster after 0.32 s. Dreamer predicted 7.49 km/h more. At 1.28 s it predicted the wrong direction.

**[Follow one decision through the model](docs/MODEL.md)** · [Training data and updates](docs/MODEL.md#what-the-driver-learned) · [Train from new recordings](scripts/distill/fit.md)

## Where did the driver fail?

The same 1.12 setting that finished fastest on the GPU [failed on the Mac](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.8.0/rise-1.12.mp4). The car left the road after Turn 13. A previous unfilmed check finished. [Why the two runs matter](evidence/speed8/README.md#why-keep-the-112-failure)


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
