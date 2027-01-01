# Dreamer Corsa Bench

**Can your model predict what a steering or pedal change will do?** Give it the last 32 camera images, speed, turn rate and controls. Ask it to predict the next 1.28 seconds. Compare its forecasts with the same actions in [LibreCorsa](https://github.com/sabdulmajid/librecorsa/tree/910669354127b71c3905c8cae0d31aefb695532a).

This project shares a simulator with the [Dreamer Corsa driver](../README.md). You can test a model here without training a racing policy.

## Reproduce the baselines

Use a plain clone and Python 3.11 or later. Run from the repository root. No packages, GPU, browser, submodules or model downloads are required for this test.

```sh
git clone --depth 1 https://github.com/sabdulmajid/dreamer-corsa.git
cd dreamer-corsa
python3 -m bench --verify
```

The command verifies both input files and recomputes the [published scores](results.json). For a machine-readable report with 40 forecasts per model, run `python3 -m bench --json`.

| Mean absolute error ↓ | Hold current motion | Simple dynamics |
| --- | ---: | ---: |
| Speed on the unchanged run | 16.8083 km/h | 7.4318 km/h |
| Turn rate on the unchanged run | 0.18200 rad/s | 0.14794 rad/s |
| Speed change caused by a pedal shift | 6.1190 km/h | 3.0877 km/h |
| Turn-rate change caused by a pedal shift | 0.03665 rad/s | 0.03512 rad/s |
| Speed change caused by a steering shift | 1.1517 km/h | 1.1517 km/h |
| Turn-rate change caused by a steering shift | 0.12134 rad/s | 0.09670 rad/s |

**Hold** repeats the last speed and turn rate. **Simple dynamics** estimates acceleration, drag and turning from the commands. Its speed equation ignores steering, so both predict zero speed change when only steering changes. Neither baseline uses the camera or learned weights. [Baseline code](baselines.py)

We tested eight moments from one familiar circuit. Four pedal shifts had almost no effect on the requested controls after clipping. We excluded those four from the averages. Eight of the 16 steering alternatives left the road. Their errors cover only the steps before departure. [Cases, failure accounting and scoring](PROTOCOL.md)

## An example where both baselines miss the effect

At 11.68 seconds after reset, the car was turning left at about 295 km/h. We reduced throttle from 100% to 65% for 0.32 seconds. Then we resumed the original commands. Steering stayed the same.

| Time after change | Simulator speed difference | Simple dynamics prediction |
| --- | ---: | ---: |
| 0.32 s | −1.81 km/h | −4.62 km/h |
| 0.64 s | +0.10 km/h | −4.17 km/h |
| 1.28 s | **+5.31 km/h** | **−3.39 km/h** |

These differences compare the changed car with the unchanged car at the same time. The simple model missed the reversal. This one example cannot tell us why it happened or whether the car would finish a lap sooner. [Reproduce this comparison](PROTOCOL.md#inspect-the-throttle-change)

## Connect a model

Save the following example as `my_model.py` beside the repository's Makefile. It reproduces the Hold baseline.

```python
from bench import Forecast


class MyModel:
    def reset(self, seed):
        self.last = None

    def observe(self, observation):
        self.last = observation

    def predict(self, commands):
        n = len(commands)
        return Forecast((self.last.speed_mps,) * n, (self.last.yaw_rad_s,) * n)
```

```sh
python3 -m bench --model my_model:MyModel
```

Use any importable `module:factory` that constructs your model without arguments. Load weights once in the constructor. Clear memory and initialize random state in `reset`. Each forecast starts with the same seed and a fresh history. Use `--seed 17` to run a different seed.

| Interface | What the model receives or returns |
| --- | --- |
| `observe(observation)` | One 64 × 64 RGB image as 12,288 bytes, `speed_mps`, `yaw_rad_s` and `previous_command`. Called 32 times in order. |
| `previous_command` | The command that produced this reading. The first value is `None`. |
| `predict(commands)` | 32 proposed (steering, pedal) pairs. Both range from −1 to 1. Right and throttle are positive. Left and braking are negative. |
| `Forecast` | 32 future speeds in m/s and 32 turn rates in rad/s. The first pair describes the car **after** the first command. |

The benchmark calls your code locally. Use only trusted adapters. The model receives no map, simulator state, future camera frames or labels through the [interface](api.py). The answers are public, so this is an open development test. Do not use the answers for training or claim performance on unseen tracks.

## Other ways to use Bench

- **Predict latent features.** Use the [Stable Worldmodel adapter](stable_worldmodel/README.md) and supply a function that converts predicted features to vehicle motion.
- **Drive the car.** A [live driver](live/README.md) chooses one command at a time in the headless browser. It sees no proposed future commands.
- **Rebuild the sample.** Follow the [collection procedure](PROTOCOL.md#rebuild-the-sample) to run the original car and [branch the physics](physics/README.md) from each decision.
- **Check a change.** Run `make bench PYTHON=python3`. The repository's `make check` also runs these checks.

The [sample credits and terms](sample/README.md) cover the camera data. This code uses the repository's [AGPL license](../LICENSE).
