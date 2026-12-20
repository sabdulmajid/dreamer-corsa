# Dreamer Corsa

**Can a camera driver learn a racing line from fast laps and use it on a new circuit?** A DreamerV3 driver trained in LibreCorsa's built-in LC26 cut **5.900 seconds** from the previous driver's RISE lap and reached **232.7 km/h**. It went farther on both new circuits. It finished neither.

**[Watch the full lap](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/rise-student.mp4)** · [Compare teacher and student](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/rise-compare.mp4) · [Two unseen circuits](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/transfer.mp4) · [Predicted vs. actual](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/futures.mp4) · [Study and evidence](evidence/distill/README.md)

[![The student braking into a corner in LibreCorsa. Instruments show the speed, steering, brake and throttle.](evidence/distill/student.gif)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/rise-student.mp4)

In the clip, the student slows from 191 to 81 km/h in three seconds. The [original game recording](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/rise-original.mp4) shows the full drive without added instruments. LibreCorsa supplied the graphics, physics and timing.

## What changed on RISE?

| Driver | Clean lap | Peak speed | How it drove |
| --- | ---: | ---: | --- |
| [Dreamer 55](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/dreamer-55.mp4) | 2:16.254 | 195.0 km/h | Previous camera driver |
| [Distilled Dreamer](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/rise-student.mp4) | **2:10.354** | **232.7 km/h** | Updated world model, camera network and actor |
| [Motion 04](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.3.0/motion-04.mp4) | 1:32.820 | 299.5 km/h | Teacher fitted to this circuit |

The student improved in every sector. It had **zero wall contact and zero time off track**. Both camera drivers had one timed run under matching settings on a WATcloud RTX 3090. The student still trailed the teacher by 37.534 seconds. The fastest recorded teacher lap sets a comparison point. The optimal lap time remains unknown.

## How the driver learned

1. **Collect fast laps.** A [motion controller](docs/RISE_PACE.md) learned the sequence of steering, throttle and braking commands for RISE. Three of its runs supplied 7,439 transitions. Each transition links the current camera view and motion to one command and the next observation. A fourth lap stayed separate for prediction tests.
2. **Teach the world model.** A world model predicts how the next observations will change after an action. The fast laps trained DreamerV3's encoder, recurrent dynamics and decoder. The student predicted speed more accurately on the excluded RISE lap. [Holding the last speed fixed still did better](evidence/distill/README.md#did-the-world-model-improve).
3. **Teach the actor.** The actor chooses the controls. It learned from teacher commands and examples of how to correct speed and steering. During a drive it reads a 64 × 64 camera image, speed, turn rate and Dreamer's memory. It chooses steering and a pedal command 25 times per second. This is supervised distillation. No new reinforcement learning step ran.
4. **Check what it uses.** An offline test repeated 3,414 decisions with one input changed at a time. Raising the speed input reduced the pedal command in 99.15% of comparisons. Changing the direct camera view affected steering much more than swapping memory. The [input tests](evidence/distill/README.md#did-the-student-copy-the-teachers-behavior) leave open how much of the gain required Dreamer's memory.

## Did it transfer?

Both [driver identities and test settings](https://github.com/sabdulmajid/dreamer-corsa/commit/1d0ec22) were fixed before the first driving test at either new venue. No map, track ID, position, clock or teacher command entered the driver. Both used one fixed start per circuit. Visual landmarks can still reveal location.

| Circuit | Dreamer 55 from reset | Student from reset | Student past the start line |
| --- | ---: | ---: | ---: |
| Sachsenring Short | 58.6 m | 67.4 m | 12.4 m before contact |
| Okayama Piper | 103.5 m | 519.4 m | 239.4 m before leaving the road |

**Both scored 0/2 clean laps.** The approach to Okayama's timing line accounts for 280 m. The student covered 12.18% of the timed route. On the same short clips from the new venues, speed prediction error increased. The next experiment needs more varied training circuits and fresh test venues.

[![Camera comparison on Okayama Piper. The baseline has stopped while the student continues.](evidence/distill/transfer.png)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.4.0/transfer.mp4)

[Watch every attempt](https://github.com/sabdulmajid/dreamer-corsa/releases/tag/v0.4.0) · [Check the frozen test protocol](docs/protocols/transfer-v4.json) · [Read the forecast results and limits](evidence/distill/README.md) · [Earlier experiments](docs/HISTORY.md)

## Reproduce the study

- **Check the results.** Run `python3 scripts/distill/verify_release.py` in a checkout with Python 3.11 or later. Add the directory containing all 11 downloaded MP4s to verify their hashes. This check needs no GPU or external packages.
- **Train a student.** Follow the [data and training guide](scripts/distill/fit.md). It starts from game recordings and includes a small end-to-end check. The release includes the recipe and [data manifest](evidence/pace/high-speed-data.json). Original model weights and per-step training records stay local.
- **Run a benchmark.** See [GPU jobs](scripts/compute/README.md), [test venue setup](scripts/distill/venues.md) and the [next experiment](docs/TRANSFER_STUDY.md). A fresh model needs its own test registration. Keep the published results separate.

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
