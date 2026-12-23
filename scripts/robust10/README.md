# Repeat the camera fault study

[Research report](../../docs/ROBUSTNESS.md) · [All results](../../evidence/robust10/README.md) · [WATcloud](cluster/README.md)

A driver receives a 64 × 64 image, speed and yaw rate every 40 ms. We change the image before it reaches the policy. The original game still supplies physics, collision detection and timing.

## Inspect the published runs

From the project root, use Python 3.11. No game, GPU or private files are required.

```sh
make results
make results DRIVER_ARGS="--case 7 --seed 367"
make check
```

The first command compares clean finishes by fault duration. The second prints the four published trials with the same schedule and base driver. `make check` verifies the result tables against all recorded summaries. It also runs the checks from the earlier releases.

## Drive the car locally

Install the [game and Python environment](../driver/README.md). Use Chrome with hardware acceleration. We tested local driving on an Apple M2. The reported experiment used Chrome on RTX 3090 GPUs.

```sh
git clone --recurse-submodules https://github.com/sabdulmajid/dreamer-corsa.git
cd dreamer-corsa
make setup
make duel
```

The first duel downloads the [original actor archive](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.9.0/memory-drivers-v1.zip) and [two repair networks](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.0.0/robust-v1.npz). The installer checks SHA-256 before loading either file. If you have local copies, install them first.

```sh
PYTHONPATH=python:. .venv-driver/bin/python -m scripts.robust10.demo --prepare \
  --archive memory-drivers-v1.zip --repair robust-v1.npz
```

The default duel compares the fallback and memory repair in case 7 with actor 367. Each gets a fresh headless game. The command prints a comparison and writes JSON results and compressed telemetry into a new folder under `runs/`. A collision ends that attempt. The program still runs the other policy. A simulator or integrity error stops the command.

| Case | Length of each interruption | Simulation time |
| --- | ---: | ---: |
| 0 | None | Clean control |
| 1, 2 | 2 frames | 0.08 s |
| 3, 4 | 4 frames | 0.16 s |
| 5, 6 | 8 frames | 0.32 s |
| 7, 8 | 16 frames | 0.64 s |
| 9, 10 | 32 frames | 1.28 s |

Each schedule uses four interruptions at different decision indices. The car may stop before reaching all four. To change the schedule and one of the three base actor fits, use `make duel DRIVER_ARGS="--case 3 --seed 369"`. Seeds 367, 368 and 369 select the actor. Game and inference seeds stay at 1.

To run just one policy after installing the weights, use a new output directory. The choices are `original`, `fallback`, `robust` and `memory`.

```sh
PYTHONPATH=python:. .venv-driver/bin/python -m scripts.robust10.drive \
  --out runs/one-study --weights runs/weights/memory9 \
  --case 5 --seed 367 --arm memory
```

A repeat may differ because of rendering, hardware and numerical variation. Local runs never replace the published data.

## What each file does

| File | Role |
| --- | --- |
| [sensor.py](sensor.py) | Change the camera stream. A separate detector receives only the resulting pixels. |
| [fit.py](fit.py) | Train two networks to predict future changes in the camera’s target speed and bend. |
| [model.py](model.py) | Compute the next 32 estimates when the detector first raises an alert. |
| [drive.py](drive.py) | Run the live driver, preserve every issued command and check the game trace. |
| [replay.py](replay.py) | Measure brake agreement on one existing recording without changing the car’s path. |
| [check_replay.py](check_replay.py) | Recompute rates from matched windows. |
| [verify.py](verify.py) | Verify the 132 trial identities, clocks, scores, pairings and completion counts. |
| [events.py](events.py) | Measure speed and pedal use over each interruption, including partial ones. Compare the state and command history before the first fault. |

## Reproduce the measurements from original inputs

The public models support inference. The following commands require the private Motion 01–04 recordings and their manifest. Use a new output path. The loaders verify the source hashes. See [recording and training](../distill/fit.md) for creating your own data. New recordings need their own training and test split.

```sh
export PYTHONPATH=python:.
PY=.venv-driver/bin/python
W=runs/weights/memory9
"$PY" -m scripts.robust10.fit --base "$W/full-367.npz" \
  --motion "$MOTION" --out runs/refit
for seed in 367 368 369; do
  for arm in original fallback robust memory; do
    for condition in clean black; do
      "$PY" -m scripts.robust10.replay --weights "$W" --motion "$MOTION" \
        --seed "$seed" --arm "$arm" --condition "$condition" --out runs/replay
    done
  done
done
```

The replay uses the same frozen weights as the live study. Compare a refit's SHA-256 with [training.json](../../evidence/robust10/training.json) before substituting it. Training can vary with the software and hardware.

For the original compressed game traces, `PYTHONPATH=python:. .venv-driver/bin/python -m scripts.robust10.verify --traces "$LIVE"` repeats the private audit against the published records. The public archive contains trial hashes and summaries. It excludes raw frames, checkpoints with optimizer state, and per-step controls. The public verifier cannot reconstruct hidden neural states or certify an unseen driver from hashes alone.

With the private traces, `python3.11 -m scripts.robust10.events --traces "$LIVE"` recomputes [events.csv](../../evidence/robust10/events.csv) and compares it with the published table. The public check confirms that every row belongs to one reached interruption and that the readings are consistent with the summary. The training and sensor tests also use the driver environment. Run `PYTHONPATH=python:. .venv-driver/bin/python -m pytest -q scripts/robust10` with pytest installed.
