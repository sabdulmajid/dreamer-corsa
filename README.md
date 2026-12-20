# Dreamer Corsa

A camera driver learned to race [LibreCorsa’s](https://github.com/librecorsa/librecorsa) built-in LC26. It cut a clean lap of **RISE Short from 2:10.354 to 1:48.464** and reached **284.9 km/h**. Then it hit the wall on two generated layouts. What did it learn about braking, and what did it learn about this circuit?

**[Watch the 41-second film](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/highlights.mp4)** · [Full lap](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/early-brake.mp4) · [Predicted vs. actual](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/forecast.mp4) · [All films and results](evidence/showcase/README.md)

[![Early Brake slows from 257 to 98 km/h in three seconds before the West Hill Hairpin. Select the preview for the continuous lap.](docs/media/record-lap.gif)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/early-brake.mp4)

*West Hill Hairpin, RISE Short. The MP4s use engine sound reconstructed from the recorded controls with LibreCorsa’s own audio code. The GIFs are silent.*

## How we trained the driver

We connected the original game to [DreamerV3](https://github.com/danijar/dreamerv3), recorded each decision and built a replay check. The **world model** predicts future images and motion. The **actor** chooses steering and pedals.

- **Data.** The training set used 10 runs on RISE Short. [Seven reference runs](evidence/actual-game-v2/datasets.json) supplied 44,202 examples of driving and recovery. [Three fast laps](evidence/pace/high-speed-data.json) from a controller fitted to this circuit added 7,439 examples. We reserved a fourth fast lap for prediction tests.
- **Training.** We fine-tuned Dreamer’s world model for 156 updates on the fast laps. We then kept it fixed. For **Early Brake**, we trained a camera network on batches sampled from 51,641 examples to estimate bends and target speed. We trained the actor to copy the teacher and correct speed and turn errors. [Training details](evidence/showcase/README.md#training-data)
- **Driving.** Every 40 ms the driver gets a 64 × 64 image, speed, turn rate and memory of earlier observations and actions. Only training uses the circuit map and teacher. The driver can still recognize landmarks.

## What went wrong at Turn 7?

[![Balanced brakes on the left. Attack applies throttle and runs wide at the South Hairpin on the right.](docs/media/south-hairpin.gif)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/turn-seven.mp4)

At 3,400 m, **Attack** was doing 119.6 km/h at 99.7% throttle. **Balanced** was doing 104.2 km/h at 1.7%. Attack ran off the road about 27 m later. The cars also took different lines. [Watch the nine-second comparison](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/turn-seven.mp4) or [inspect the controls](evidence/limit/corner.json).

We moved braking earlier in the training targets and kept high speeds on straights. Early Brake beat Balanced by **3.016 s**. Each of the four new drivers had one GPU attempt in this comparison. The [recorded public leader](evidence/limit/leader.json) was still 22.776 s faster.

## Does it transfer?

We built [a circuit generator](docs/VARIANTS.md) to change bends and rebuild the road and walls. Early Brake [crashed on both development circuits](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/training-roads.mp4). A fast lap on the training circuit alone cannot establish that the driver learned to race on new roads.

[Study and limitations](evidence/limit/README.md) · [Camera resolution tests](evidence/resolution/README.md) · [Earlier studies](docs/HISTORY.md) · [Train a driver](scripts/distill/fit.md) · [Verify the films](evidence/showcase/README.md#verification)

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

The LibreCorsa fork is pinned to [`9106693`](https://github.com/sabdulmajid/librecorsa/tree/910669354127b71c3905c8cae0d31aefb695532a), based on upstream [`db2ae4b`](https://github.com/librecorsa/librecorsa/tree/db2ae4b0a8c8fd25ee3ecc0c6f17a64ff29a2580). DreamerV3 source is pinned to [`e01491f`](https://github.com/danijar/dreamerv3/tree/e01491fad6434b2245a3b8ca201dd7faedcc458c). This independent research project uses the original game and Dreamer code under their respective licenses.

Project integration code uses AGPL-3.0-or-later. Retain upstream copyright and license notices. Dreamer retains its MIT license. Original generated track assets have their own explicit license. Vehicle physics data retains its upstream provenance. The LC26 and RISE ship with the game. Separate hosted assets are required for the transfer circuits.


RISE Motordrome by Alp Yalay (LibreCorsa), [https://librecorsa.org](https://librecorsa.org). [Circuit license](https://github.com/sabdulmajid/librecorsa/blob/910669354127b71c3905c8cae0d31aefb695532a/public/tracks/rwanda_official/LICENSE.md) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). We used the unmodified short layout.

[Vehicle, circuit and sound credits](evidence/showcase/README.md#credits)
