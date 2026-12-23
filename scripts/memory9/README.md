# Reproduce the memory comparison

The [replay report](../../evidence/memory9/README.md) compares commands on one recorded RISE drive. You can audit the published numbers with Python alone. For a live run, install the nine independently fitted policies. No training data or GPU is needed to drive.

## Check the results and install the drivers

From the project root, run

```sh
python3 scripts/memory9/verify.py
python3 scripts/memory9/archive.py
python3 scripts/memory9/verify.py --weights runs/weights/memory9
```

The installer downloads [memory-drivers-v1.zip](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.9.0/memory-drivers-v1.zip) into memory. It checks the ZIP hash and all nine weight hashes before it writes any file. It creates a short JSON record beside each policy. It keeps matching files and stops if a file differs. Use `--archive PATH` for a local ZIP or `--out DIRECTORY` for another destination.

## Drive in LibreCorsa

Follow [the setup instructions](../driver/README.md) first. Run one complete RISE attempt with the recurrent policy.

```sh
PYTHONPATH=python:. .venv-driver/bin/python -m scripts.closed9.drive \
  --fits runs/weights/memory9 --out runs/comparison \
  --seed 367 --arm full --road rise
```

To check the trained arrays against the original 1.00 driver from `make setup`, run

```sh
python3 scripts/memory9/verify.py --weights runs/weights/memory9 \
  --reference runs/weights/lc26-rise-v1.npz
```

Repeat the driving command with `--arm reset` and `--arm road` to compare all three drivers. The fitting seeds are 367, 368 and 369. Use a new output directory to repeat the same combination. The driver writes a trace and a result file. It does not make a film. The [closed-loop plan](../../evidence/closed9/plan.json) defines the starts and scoring for all five circuits.

## Refit from the archived recordings

The original recordings and training checkpoint stay outside Git. These commands require those exact inputs. For a new dataset, see [training from fresh recordings](../distill/fit.md). A fresh dataset needs its own evaluation.

Use the [learning environment](../../docs/RUN_GAME.md) with Python 3.11. Set the input variables to the local folders. Supply the four demonstration sets in the order shown. `WORLD` contains the original RISE-adapted checkpoint. `CAMERA` contains the original unscaled Early Brake camera. `MOTION` contains the [four motion recordings](../../evidence/pace/high-speed-data.json).

```sh
export PYTHONPATH=python:.
python -m scripts.memory9.train --world "$WORLD" --camera "$CAMERA" --motion "$MOTION" \
  --dataset "$CLEAN" --dataset "$RECOVERY" --dataset "$CENTER" \
  --dataset "$CENTER_RECOVERY" --out runs/memory-fit
python -m scripts.memory9.score --weights runs/memory-fit --motion "$MOTION" \
  --reference runs/weights/lc26-rise-v1.npz --out runs/memory-replay
```

For a small integration test, add `--pilot` to training and use another output directory. It fits 100 updates on Motion 02 for each input set. The scorer rejects pilot weights. For the full experiment, the scorer requires all 98 inference arrays of the recurrent fit at seed 367 to match the released 1.00 policy exactly. Different hardware or math libraries can change the weights. The scorer retains predictions locally. Publish only the block totals and the JSON summary.
