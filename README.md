# Dreamer Corsa

**Can a racing agent learn to brake later without memorizing a circuit?** We trained a camera driver in [LibreCorsa](https://github.com/librecorsa/librecorsa) with its built-in LC26. On RISE Short, the fastest clean camera lap improved from 2:10.354 to **1:48.464**, a 16.8% cut in time. The same driver hit a wall on both generated roads.

**[Watch the full lap](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/pace-d.mp4)** · [Watch two drivers enter the same hairpin](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/corner.mp4) · [Compare v0.4 with Pace A](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/compare.mp4) · [Predicted vs. actual](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/futures-d.mp4) · [Study and evidence](evidence/limit/README.md)

[![The built-in LC26 brakes into the West Hill Hairpin on RISE. Instruments show the actual controls and game clock.](evidence/limit/d/pace-d.gif)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/pace-d.mp4)

At 46.08 seconds in the video, D enters the braking zone at 256.9 km/h. Three seconds later it is at 97.9 km/h. LibreCorsa rendered the camera and ran the physics. We added instruments outside the game view. [Original video](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/rise-d.mp4)

## How fast did it go?

| Driver | RISE Short | Peak speed | What changed |
| --- | ---: | ---: | --- |
| [v0.4](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/rise-student.mp4) | 2:10.354 | 232.7 km/h | Previous DreamerV3 driver |
| [Pace A](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/fastest.mp4) | 1:51.480 | 271.1 km/h | Higher speed targets and later braking |
| [B](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/rise-b.mp4) and [C](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/rise-c.mp4) | Off track | 284.0 and 285.0 km/h | Both left the road near Turn 7 |
| [Pace D](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/pace-d.mp4) | **1:48.464** | **284.9 km/h** | Earlier braking with fast straight targets |
| [Motion 04](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/motion-04.mp4) | 1:32.820 | 299.5 km/h | Teacher fitted to the circuit |
| [Public V2 leader](evidence/limit/leader.json) | 1:25.688 | 325.5 km/h | Recorded reference |

We tested each new camera driver from the same start on WATcloud. **A** won the [planned three-driver comparison](evidence/limit/plan.json). It saved 18.874 seconds with no contact or time off track. At Turn 6, B and C carried about 15 km/h more speed than A. Both applied near-full throttle before the second bend. We used these failures to design **D**. It gained a further 3.016 seconds and finished cleanly.

D is **22.776 seconds behind** the public lap. The [speed study](evidence/limit/README.md#how-fast-can-the-lc26-go) also tested the car on a 6 km straight. With full throttle at RISE altitude it peaked at 316.3 km/h. With the low-drag button it reached 345.8 km/h. That button is unavailable to the driver. Neither test establishes an optimal lap.

## How did it learn?

1. **Record fast laps.** Three teacher laps supplied 7,439 examples of racing at speed. Four sets of slower laps and recoveries added 44,202 examples.
2. **Learn motion and controls.** A world model predicts what happens after a command. The actor chooses the next command. We kept the RISE-trained DreamerV3 world fixed for the pace comparison and retrained each camera network and actor. Training used road geometry to label bends, speed and braking points.
3. **Drive from sensors.** Every 40 ms the actor uses a 64 × 64 image, speed, turn rate and Dreamer's memory. It has no map, position, lap clock, track ID or teacher during the drive. Visual landmarks can still reveal location.
4. **Check the results.** We checked game timing and replayed each recorded decision. [Turn-by-turn results and limits](evidence/limit/README.md) include the failed runs. Replay checks whether the saved driver produces the recorded command. It does not prove that the next lap will be clean.

## Does it work on different roads?

[![Two procedurally generated training layouts with the reference driver's braking locations](evidence/limit/circuits.png)](docs/VARIANTS.md)

The [generator](docs/VARIANTS.md) changes turn radii, adds left-right combinations and rebuilds the road and collision surfaces. [Reference laps on seed 0](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/arc0-reference.mp4) and [seed 1](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/arc1-reference.mp4) produced **5,363 new transitions**. [Pace D](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/generated-d.mp4), [Pace A](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/generated-a.mp4) and [the previous driver](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.5.0/generated.mp4) each collided on both courses. These are development roads. We kept the reserved test families closed. [Watch the two earlier tests on official venues](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/transfer.mp4).

- **More roads helped some predictions.** Replacing 46 of 114 training clips with generated data reduced speed prediction error on a second generated circuit from 94.0 to 44.6 km/h. It hurt RISE accuracy. A constant-speed guess still won. These [separate world model fits](evidence/limit/adapt.json) never controlled a timed lap.
- **More pixels did not fix the problem.** In [12 matched camera fits](evidence/resolution/README.md), 64 × 64 gave the lowest target-speed error. Larger inputs helped some steering measures. Only the 64 × 64 driver ran full laps.

## Try it

- **Verify the results.** Run `python3 scripts/limit/verify.py` with Python 3.11 or newer. Add a folder containing all [release videos](https://github.com/sabdulmajid/dreamer-corsa/releases/tag/v0.5.0) to verify their hashes. No GPU or external packages are required for this check.
- **Train a driver.** Use the [training guide](scripts/distill/fit.md), [data manifest](evidence/pace/high-speed-data.json) and [GPU jobs](scripts/compute/README.md). Start with `--smoke --pace a`. The repository provides code, measurements and videos. Original model weights and per-step training data stay local.
- **Build a circuit.** Follow the [generator guide](docs/VARIANTS.md) to create the mesh, validate the road, drive the LC26 and import the resulting arrays. See [earlier studies](docs/HISTORY.md) for the first new-venue tests.

## Run the original game locally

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

## Source and licenses

The LibreCorsa fork is pinned to [`9106693`](https://github.com/sabdulmajid/librecorsa/tree/910669354127b71c3905c8cae0d31aefb695532a), based on upstream [`db2ae4b`](https://github.com/librecorsa/librecorsa/tree/db2ae4b0a8c8fd25ee3ecc0c6f17a64ff29a2580). DreamerV3 source is pinned to [`e01491f`](https://github.com/danijar/dreamerv3/tree/e01491fad6434b2245a3b8ca201dd7faedcc458c). This independent research project uses the original game and Dreamer code under their respective licenses.

Project integration code uses AGPL-3.0-or-later. Retain upstream copyright and license notices. Dreamer retains its MIT license. Original generated track assets have their own explicit license. Vehicle physics data retains its upstream provenance. The LC26 and RISE ship with the game. Separate hosted assets are required for the transfer circuits.
