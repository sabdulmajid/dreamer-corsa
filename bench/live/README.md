# Run a driver in LibreCorsa

Use this optional check to connect a Python driver to the original LC26 car and RISE Short circuit. The game waits for each command. The [offline forecast benchmark](../README.md) works without the browser.

## Start the game

Use a Unix shell at the repository root. Install Python 3.11, Git, Node.js 24 with npm, and Chrome with hardware WebGL. Start one game per checkout. The setup below installs the existing driver environment without downloading model weights. Skip the first two lines if you already ran `make setup`.

```sh
git submodule update --init --recursive
python3.11 scripts/driver/setup.py --venv .venv-driver
PYTHONPATH=python:. .venv-driver/bin/python -m bench.live
```

The default `bench.live:Straight` driver requests 35% throttle and zero steering. Expect 25 decisions, one second of simulated time and a `time_limit` stop. This checks the connection only. The first browser startup can take a minute.

## Connect your driver

Save this example as `my_driver.py` in an importable directory. Only load code you trust. The driver runs in the evaluator process.

```python
from bench import Command, Observation


class MyDriver:
    def reset(self, seed: int) -> None:
        self.target_mps = 12.0

    def act(self, observation: Observation) -> Command:
        # Short speed-control example for the start straight.
        error = self.target_mps - observation.speed_mps
        return 0.0, max(-1.0, min(1.0, error * 0.15))
```

```sh
PYTHONPATH=python:.:/path/to/your/module .venv-driver/bin/python -m bench.live \
  --driver my_driver:MyDriver --seed 42 --steps 25 --record runs/bench-example
```

The runner calls a no-argument factory, then `reset(seed)` once. The game receives the same seed. Every 40 ms of simulation, `act` sees only the following inputs.

- `rgb` contains 12,288 bytes in row-major RGB order. Use `np.frombuffer(observation.rgb, np.uint8).reshape(64, 64, 3)` to read the image.
- `speed_mps` and `yaw_rad_s` come from the game's float32 motion sensors.
- `previous_command` is `None` at reset, then the last issued steering and pedal pair after float32 conversion.

Return a tuple of two finite numbers in [−1, 1]. Positive steering turns right. Positive pedal applies throttle and negative pedal brakes. The [game adapter](../../python/corsa_env/game.py) checks that the teacher and automatic recovery are off. Each command lasts 20 physics ticks. The driver gets no future observations, route information or rewards.

## Replay a recording

```sh
PYTHONPATH=python:. .venv-driver/bin/python -m bench.live \
  --commands runs/bench-example/recording.json --record runs/bench-replay
```

Replay uses only `seed` and `commands` from the JSON file. It bypasses the driver. A stop before the requested limit ends the episode. Check the reported reason and command count. Different graphics hardware can produce different pixels.

Use a new directory for each recording. Without `--record`, only the summary prints. A successful recording includes three files.

| File | Contents |
| --- | --- |
| `rgb.bin` | Consecutive raw RGB frames. Frame 0 is the reset. Read frame i at byte offset i × 12,288. |
| `recording.json` | Seed, issued commands and full-precision speed and yaw rate for physics checks. Command i moves the car from reading i to reading i+1. N commands give N+1 images and motion pairs. |
| `summary.json` | Driver or replay mode, simulator revision, track hash, command counts, stop reason and time off track or in contact. |

These local checks do not certify a lap. Follow the [evidence rules](../../docs/EVIDENCE.md) for public results.
