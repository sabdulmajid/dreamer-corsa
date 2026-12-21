# Dreamer Corsa

**Can a race car learn when to brake without a map?** We connected [LibreCorsa’s LC26](https://github.com/librecorsa/librecorsa) to DreamerV3’s world model and a camera network. We taught the driver to steer and use the pedals with examples from a faster controller fitted to one circuit.

- **Speed on the training circuit.** We cut the clean lap time on RISE Short from 2:10.354 to **1:47.380** across development.
- **Driving on new circuits.** A separate setting with road-edge detection and lower speed targets finished **both unseen layouts** on the first attempt. The RISE baseline crashed on both.

**[How the driver works](docs/MODEL.md)** · [Training data](docs/MODEL.md#what-the-driver-learned) · [What Dreamer can predict](docs/MODEL.md#how-accurate-were-the-predictions)

**[Fastest lap](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/higher-target.mp4)** · [Two new circuits in 30 seconds](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/new-roads.mp4) · [41-second highlights](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/highlights.mp4) · [Film guide](evidence/showcase/README.md)

[![Higher Target brakes into the West Hill Hairpin. Select for a continuous recording with engine sound.](docs/media/record-lap.gif)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/higher-target.mp4)

*The fastest RISE driver peaked at 290.7 km/h. At the West Hill Hairpin it slowed from 266 to 97 km/h in three seconds. We reconstructed engine sound from the recorded controls with [LibreCorsa’s audio code](scripts/showcase/AUDIO.md).*

## From a camera image to a braking command

Every 40 ms of simulated time, Dreamer updates its memory using a 64 × 64 image, speed, turn rate and the previous command. A second network reads a strip of the image to estimate the bend and target speed. The driving policy combines both paths to choose steering and either throttle or brake.

Training combined Dreamer’s imagined futures with later supervised learning from demonstrations and control rules. During a lap, the driver makes one decision at a time without a map, position, clock or teacher. The [forecast video](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/forecast.mp4) tests predictions after the drive. [Follow one decision through the model](docs/MODEL.md#one-driving-decision).

## Why did one car miss Turn 7?

[![Balanced on the left stays on track. Attack on the right accelerates between bends and runs wide.](docs/media/south-hairpin.gif)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/turn-seven.mp4)

At 3,400 m, Attack used 99.7% throttle at 119.6 km/h. Balanced used 1.7% at 104.2 km/h. Attack ran wide about 27 m later. The cars also took different lines. [Watch nine seconds of telemetry](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/turn-seven.mp4) or [inspect the readings](evidence/limit/corner.json).

The **RISE baseline** (*Early Brake* in the films) finished in 1:48.464. The **RISE speed adjustment** (*Higher Target*) raised the targets on fast sections and saved another 1.084 s without retraining. [All lap times, failures and comparisons](evidence/speed/README.md)

## Does it transfer?

[![Arc Park and Switchback supplied training data. North Loop and South Loop were held out.](evidence/transfer/layouts.png)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/new-roads.mp4)

We built a circuit generator and used Arc Park and Switchback to train **road-edge guidance** (*Road Edges* in the films). It uses the boundary between grass and asphalt to estimate bends and sets lower speed targets. It shares the RISE baseline’s world model and driving policy.

| First attempt | RISE baseline | Road-edge guidance |
| --- | ---: | ---: |
| North Loop | [Collision after 167 m](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/north-loop-early-brake.mp4) | [**1:35.268**](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/north-loop-road-edges.mp4) |
| South Loop | [Collision after 180 m](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/south-loop-early-brake.mp4) | [**1:40.386**](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/south-loop-road-edges.mp4) |

The driver with road-edge guidance peaked near **107 km/h**. [Slowing the baseline alone](evidence/controls/README.md) still led to two crashes on the training roads. Both test roads share the training roads’ appearance. We haven’t shown high-speed transfer or tested the fastest RISE driver on these roads.

[Audit the unseen laps](evidence/transfer/README.md) · [Train a driver](scripts/distill/fit.md) · [Build a circuit](docs/VARIANTS.md) · [Camera resolution](evidence/resolution/README.md) · [Earlier studies](docs/HISTORY.md)

## Check the results

Run `python3 scripts/showcase/results.py` from the repository root with Python 3.11 or later. This checks the published records without a GPU. Replaying the original decisions requires the private weights and per-step recordings. [Train on fresh recordings](scripts/distill/fit.md).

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

The [actual-game contract](docs/ACTUAL_GAME.md) describes model observations and evidence. The fork's [research bridge guide](https://github.com/sabdulmajid/librecorsa/blob/910669354127b71c3905c8cae0d31aefb695532a/docs/research-bridge.md) describes fixed-step control and checks. Linux jobs must supply an installed GPU-capable Chromium executable through `CORSA_CHROME_PATH` and verify actual hardware rendering before training.

</details>

## Source and licenses

The [game fork](https://github.com/sabdulmajid/librecorsa) is pinned to [`9106693`](https://github.com/sabdulmajid/librecorsa/tree/910669354127b71c3905c8cae0d31aefb695532a), based on upstream [`db2ae4b`](https://github.com/librecorsa/librecorsa/tree/db2ae4b0a8c8fd25ee3ecc0c6f17a64ff29a2580). DreamerV3 source is pinned to [`e01491f`](https://github.com/danijar/dreamerv3/tree/e01491fad6434b2245a3b8ca201dd7faedcc458c). This independent research project uses the original game and Dreamer code under their respective licenses.

Project integration code uses AGPL-3.0-or-later. Retain upstream copyright and license notices. Dreamer retains its MIT license. Original generated track assets have their own explicit license. Vehicle physics data retains its upstream provenance. The LC26 and RISE ship with the game. The [earlier tests on official venues](evidence/distill/README.md#can-it-drive-a-new-circuit) require separate hosted assets.

RISE Motordrome by Alp Yalay (LibreCorsa), [https://librecorsa.org](https://librecorsa.org). [Circuit license](https://github.com/sabdulmajid/librecorsa/blob/910669354127b71c3905c8cae0d31aefb695532a/public/tracks/rwanda_official/LICENSE.md) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). We used the unmodified short layout.

[Vehicle, circuit and sound credits](evidence/showcase/README.md#credits)
