# Dreamer Corsa

**Can a camera driver race on a circuit it has never seen?** We trained a DreamerV3 driver in [LibreCorsa’s](https://github.com/librecorsa/librecorsa) built-in LC26. It cut a clean lap of RISE Short from 2:10.354 to **1:47.380**. A slower version finished **two unseen layouts** on its first attempt at each.

**[Fastest lap](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/higher-target.mp4)** · [Two new circuits in 30 seconds](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/new-roads.mp4) · [41-second highlights](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/highlights.mp4) · [Film guide](evidence/showcase/README.md)

[![Higher Target brakes into the West Hill Hairpin. Select for a continuous recording with engine sound.](docs/media/record-lap.gif)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/higher-target.mp4)

*Higher Target peaked at 290.7 km/h. At the West Hill Hairpin it slowed from 266 to 97 km/h in three seconds. We reconstructed engine sound from the recorded controls with [LibreCorsa’s audio code](scripts/showcase/AUDIO.md).*

## How we trained the driver

We connected [DreamerV3](https://github.com/danijar/dreamerv3) to the game, built a circuit generator and added checks that replay each decision.

1. **Training data.** Our 10 runs came from RISE Short. [Seven reference and recovery runs](evidence/actual-game-v2/datasets.json) supplied 44,202 examples. [Three fast laps](evidence/pace/high-speed-data.json) from a controller fitted to RISE added 7,439. We reserved a fourth fast lap for prediction tests.
2. **Supervised learning.** We fine-tuned Dreamer’s world model for 156 updates to [predict future images and motion](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/forecast.mp4). We then kept it fixed. A camera network learned to estimate bends and target speed from 51,641 examples. The actor learned steering and pedal control from teacher commands and simulated speed and turn errors. [Training details](evidence/showcase/README.md#training-data)
3. **Driving.** Every 40 ms the actor uses a 64 × 64 image, speed, turn rate and memory. The map, position, lap clock and teacher are unavailable. Landmarks can still reveal location.

## Why did one car miss Turn 7?

[![Balanced on the left stays on track. Attack on the right accelerates between bends and runs wide.](docs/media/south-hairpin.gif)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/turn-seven.mp4)

At 3,400 m, Attack used 99.7% throttle at 119.6 km/h. Balanced used 1.7% at 104.2 km/h. Attack ran wide about 27 m later. The cars also took different lines. [Watch nine seconds of telemetry](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/turn-seven.mp4) or [inspect the readings](evidence/limit/corner.json).

**Early Brake** slowed sooner and finished in 1:48.464. **Higher Target** kept the actor and raised the camera’s speed targets on fast sections. It saved another 1.084 s. [All lap times, failures and comparisons](evidence/speed/README.md)

## Does it transfer?

[![Arc Park and Switchback supplied training data. North Loop and South Loop were held out.](evidence/transfer/layouts.png)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/new-roads.mp4)

We used **5,363 examples** from two generated roads to teach **Road Edges** how to estimate bends. It detects grass beside the asphalt and uses a conservative speed rule. It shares Early Brake’s Dreamer model and actor.

| First attempt | Early Brake | Road Edges |
| --- | ---: | ---: |
| North Loop | [Collision after 167 m](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/north-loop-early-brake.mp4) | [**1:35.268**](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/north-loop-road-edges.mp4) |
| South Loop | [Collision after 180 m](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/south-loop-early-brake.mp4) | [**1:40.386**](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/south-loop-road-edges.mp4) |

Road Edges peaked near **107 km/h**. [Slowing Early Brake alone](evidence/controls/README.md) still led to two crashes on the training roads. Both test roads share the training roads’ appearance. We haven’t shown high-speed transfer or tested the fastest RISE driver on these roads.

[Audit the unseen laps](evidence/transfer/README.md) · [Train a driver](scripts/distill/fit.md) · [Build a circuit](docs/VARIANTS.md) · [Camera resolution](evidence/resolution/README.md) · [Earlier studies](docs/HISTORY.md)

<details>
<summary>Run the game locally and inspect the research interface</summary>

Requires Git, npm, and Chrome. The root npm lock file installs a project-local Node 24 binary.

```sh
git clone --recurse-submodules https://github.com/sabdulmajid/dreamer-corsa.git
cd dreamer-corsa
npm ci
export PATH="$PWD/node_modules/node/bin:$PATH"
cd vendor/librecorsa
npm ci
NEXT_PUBLIC_HOSTED_CONTENT=0 NEXT_PUBLIC_ONLINE_API='' npm run dev -- --hostname 127.0.0.1 --port 3015
```

Open [the local game](http://127.0.0.1:3015/play?track=rwanda_official_short&car=lc26&lc26engine=rigid&sim=main). The original LC26 and RISE assets are included. The empty online API setting keeps research activity off the public leaderboard and usage service.

The repository includes source, film links, data manifests and aggregate results. Model weights and per-step recordings stay local. The [training guide](scripts/distill/fit.md) explains how to collect fresh examples.

The [actual-game contract](docs/ACTUAL_GAME.md) describes model observations and evidence. The fork's [research bridge guide](https://github.com/sabdulmajid/librecorsa/blob/910669354127b71c3905c8cae0d31aefb695532a/docs/research-bridge.md) describes fixed-step control and checks. Linux jobs must supply an installed GPU-capable Chromium executable through `CORSA_CHROME_PATH` and verify actual hardware rendering before training.

</details>

## Source and licenses

The [game fork](https://github.com/sabdulmajid/librecorsa) is pinned to [`9106693`](https://github.com/sabdulmajid/librecorsa/tree/910669354127b71c3905c8cae0d31aefb695532a), based on upstream [`db2ae4b`](https://github.com/librecorsa/librecorsa/tree/db2ae4b0a8c8fd25ee3ecc0c6f17a64ff29a2580). DreamerV3 source is pinned to [`e01491f`](https://github.com/danijar/dreamerv3/tree/e01491fad6434b2245a3b8ca201dd7faedcc458c). This independent research project uses the original game and Dreamer code under their respective licenses.

Project integration code uses AGPL-3.0-or-later. Retain upstream copyright and license notices. Dreamer retains its MIT license. Original generated track assets have their own explicit license. Vehicle physics data retains its upstream provenance. The LC26 and RISE ship with the game. Separate hosted assets are required for the transfer circuits.

RISE Motordrome by Alp Yalay (LibreCorsa), [https://librecorsa.org](https://librecorsa.org). [Circuit license](https://github.com/sabdulmajid/librecorsa/blob/910669354127b71c3905c8cae0d31aefb695532a/public/tracks/rwanda_official/LICENSE.md) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). We used the unmodified short layout.

[Vehicle, circuit and sound credits](evidence/showcase/README.md#credits)
