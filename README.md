# Dreamer Corsa

Dreamer Corsa drove a simulated race car around RISE Motordrome Short in **1:42.184**. It beat its previous best of 1:45.642 on all three test starts.

The driver uses a **64 × 64 camera image**, speed and turn rate. We trained it on RISE in [LibreCorsa](https://github.com/librecorsa/librecorsa). It also finished two unfamiliar circuits, about half a second slower on each than our existing adaptive driver.

[![Dreamer Corsa’s 1:42.184 lap with the model’s 64 × 64 input on the left and a synchronized onboard replay on the right.](docs/media/rise-side-by-side.png)](https://aymanam.com/blog/dreamer-corsa#fastest-lap)

[Watch the two views side by side](https://aymanam.com/blog/dreamer-corsa#fastest-lap) with engine sound or [download the 1080p MP4](https://aymanam.com/downloads/dreamer-corsa/RISE-side-by-side.mp4) (47 MB).

Read [Driving with a world model](https://aymanam.com/blog/dreamer-corsa) for the story behind the experiments. You can [run this driver](scripts/policy13/README.md#run-the-selected-policy) or [inspect the results](evidence/policy13/README.md).

**[Dreamer Corsa Bench](bench/README.md)** is a separate project in this repository. Test how well your model predicts what happens when the driver changes steering or pedal input. Run `python3 -m bench --verify` from a plain clone with Python 3.11 or later. The sample includes camera images and simulator measurements.

## What changed?

We used a controller fitted to RISE as an instructor. We trained a camera network to predict its path through each bend. With that estimate, the car followed the instructor’s line more closely. It reached the three-kilometre mark 1.55 seconds sooner on average. **It finished none of the three laps.** We chose that distance [after seeing the failures](evidence/line12/README.md).

These silent clips show the 64 × 64 images the policy received. Select a clip to open the video player.

<table>
  <tr>
    <th>Run 4</th>
    <th>Run 5</th>
    <th>Run 6</th>
  </tr>
  <tr>
    <td align="center">
      <a href="https://aymanam.com/blog/dreamer-corsa#attempt-4">
        <picture>
          <source media="(prefers-reduced-motion: reduce)" srcset="docs/media/line12-run4-turn7.png">
          <img src="docs/media/line12-run4-turn7.gif" width="192" alt="The car crosses the edge of the road before the South Hairpin">
        </picture>
      </a>
    </td>
    <td align="center">
      <a href="https://aymanam.com/blog/dreamer-corsa#attempt-5">
        <picture>
          <source media="(prefers-reduced-motion: reduce)" srcset="docs/media/line12-run5-turn13.png">
          <img src="docs/media/line12-run5-turn13.gif" width="192" alt="The car spins and starts travelling back along the circuit">
        </picture>
      </a>
    </td>
    <td align="center">
      <a href="https://aymanam.com/blog/dreamer-corsa#attempt-6">
        <picture>
          <source media="(prefers-reduced-motion: reduce)" srcset="docs/media/line12-run6-turn7.png">
          <img src="docs/media/line12-run6-turn7.gif" width="192" alt="The car runs wide on the approach to the South Hairpin">
        </picture>
      </a>
    </td>
  </tr>
  <tr>
    <td>Off before Turn 7</td>
    <td>Spin after Turn 13</td>
    <td>Off before Turn 7</td>
  </tr>
</table>

The middle clip ends just after the spin, before the car left the track. The [onboard replay with engine sound](https://aymanam.com/blog/dreamer-corsa#turn-13) shows a separate development run on a Mac at Turn 13.

We kept the camera networks and DreamerV3’s world model fixed. We [retrained the **driving policy**](scripts/policy13/README.md), the network that chooses steering, throttle and braking. We used recorded commands from successful drives and calculated corrections for earlier mistakes.

The retrained policy also went off track when we tested it alone. We then asked both policies for a command at each decision. A mix of **40% retrained and 60% original** finished the development lap. Both policies used the same memory from Dreamer. We fixed that mix before the three tests below.

## Did it work?

| Test | What happened |
| --- | --- |
| Three starts on RISE Short | The blended driver finished in **1:42.184, 1:42.440 and 1:42.362**. The original RISE driver finished once, in 1:46.630. |
| A brief steering error on a straight | Both drivers recovered within two seconds. The blended driver moved less sideways but turned more sharply. |
| Two unfamiliar circuits | The blended driver and the existing adaptive driver finished both. The blended driver took **0.542 s and 0.480 s longer**. |

On the new circuits, both drivers used the visible edges of the asphalt for guidance. The layouts were new, but the scenery was familiar. So far, the speed gain is specific to RISE.

[Compare sectors, controls and failures](evidence/policy13/README.md) or [download the weights and evidence](https://github.com/sabdulmajid/dreamer-corsa/releases/tag/v1.1.0-alpha.2).

## How the car drives

Every 40 milliseconds, DreamerV3’s **world model** updates its memory using the camera image, motion and previous command. A separate network estimates where the racing line goes 8, 16 and 32 metres ahead. The policies use that information to choose the next command. LibreCorsa applies it and returns the next view.

The driver gets no map, position, lap clock or instructor commands. We [test Dreamer’s predictions separately](evidence/forecast8/README.md). The driver does not simulate several futures before choosing a move.

[Follow one decision through the model](docs/MODEL.md#one-driving-decision), [see how the camera reads a bend](docs/MODEL.md#how-the-road-network-reads-a-bend) or [explore earlier experiments and films](docs/HISTORY.md).

## Run the driver

Use Python 3.11, Make, Git, Node.js 24 with npm and Chrome with hardware acceleration.

```sh
git clone --recurse-submodules https://github.com/sabdulmajid/dreamer-corsa.git
cd dreamer-corsa
make setup
```

- **To run the driver in the film**, [download the extra weights and run the headless test](scripts/policy13/README.md#run-the-selected-policy). The second pass checks every command against the recorded inputs.
- **To watch the stable demo**, run `make demo`. It opens Chrome with the earlier driver. [Setup and controls](scripts/driver/README.md)
- **To see predicted and actual camera frames**, run [`make forecast`](scripts/driver/predict.md).

## Check the results

Run `make check` with Python 3.11 and Make. This checks the public records without installing the game. A fresh drive can differ across computers. Exact replay requires the original recordings, which stay outside Git.

The [stable release](https://github.com/sabdulmajid/dreamer-corsa/releases/tag/v1.0.0) covers a separate question. When the camera failed, holding the last image and cutting throttle produced **22 clean finishes in 30 trials**. A system that used Dreamer’s memory to repair missing readings finished **17 of 30**. [Read the study](docs/ROBUSTNESS.md) or [download the viewer for all 132 drives](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.0.0/Dreamer-Corsa.html).

## Source and licenses

The [game fork](https://github.com/sabdulmajid/librecorsa) is pinned to [`9106693`](https://github.com/sabdulmajid/librecorsa/tree/910669354127b71c3905c8cae0d31aefb695532a), based on upstream [`db2ae4b`](https://github.com/librecorsa/librecorsa/tree/db2ae4b0a8c8fd25ee3ecc0c6f17a64ff29a2580). DreamerV3 source is pinned to [`e01491f`](https://github.com/danijar/dreamerv3/tree/e01491fad6434b2245a3b8ca201dd7faedcc458c). This independent research project uses the original game and Dreamer code under their respective licenses.

Project integration code uses AGPL-3.0-or-later. Retain upstream copyright and license notices. Dreamer retains its MIT license. Original generated track assets have their own explicit license. Vehicle physics data retains its upstream provenance. The LC26 and RISE ship with the game. The [earlier tests on official venues](evidence/distill/README.md#can-it-drive-a-new-circuit) require separate hosted assets.

RISE Motordrome by Alp Yalay (LibreCorsa), [https://librecorsa.org](https://librecorsa.org). [Circuit license](https://github.com/sabdulmajid/librecorsa/blob/910669354127b71c3905c8cae0d31aefb695532a/public/tracks/rwanda_official/LICENSE.md) ([CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)). We used the unmodified short layout.

[Vehicle, circuit and sound credits](evidence/showcase/README.md#credits)
