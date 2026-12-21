# Reproduce the RISE forecasts

[Results and limits](../../evidence/forecast8/README.md) · [Model architecture](../../docs/MODEL.md)

The public check needs only Python 3.11 or later.

```sh
python3 scripts/forecast8/verify.py
```

For the numerical run, use the [learning environment](../../docs/RUN_GAME.md), Node 24 and the pinned game dependencies. Run from the repository root. The original recordings, training archive and trusted local checkpoint are required. The scripts reject other inputs. Replaying the motion forecasts does not require a browser or GPU.

- `WORLD` is the adapted world folder with `ckpt/`, `config.yaml`, `run.json` and `summary.json`.
- `FAST` holds the [four verified motion archives](../pace/prepare_motion.py) and their manifest.
- `BASE`, `GAIN`, `EXIT`, `SPRINT`, `BALANCED`, `LATE` and `ATTACK` are the respective original episode directories with `trajectory.npz`. The fastest (`GAIN`) also needs `states.json`.
- Use fresh output directories outside version control.

```sh
export PYTHONPATH=python:.
export PATH="$PWD/node_modules/node/bin:$PATH"
export TSX_TSCONFIG_PATH="$PWD/packages/sim-runner/tsconfig.json"

python -m scripts.forecast8.run --world "$WORLD" --motion "$FAST" \
  --baseline "$BASE/trajectory.npz" --speed-adjusted "$GAIN/trajectory.npz" \
  --corner-exit "$EXIT/trajectory.npz" --sprint "$SPRINT/trajectory.npz" \
  --out runs/forecast

node --import tsx scripts/forecast8/branch.ts "$GAIN/states.json" \
  > runs/forecast/branches.json

python -m scripts.forecast8.response --world "$WORLD" --motion "$FAST" \
  --previous runs/forecast/readout.npz --branches runs/forecast/branches.json \
  --speed-adjusted "$GAIN/trajectory.npz" --balanced "$BALANCED/trajectory.npz" \
  --late-brake "$LATE/trajectory.npz" --attack "$ATTACK/trajectory.npz" \
  --out runs/response
```

The first command fits the original motion readout and a separate correction. For each predicted step we combine the current features and their cumulative sum. A linear fit estimates residual speed and turn rate. Its input ramps from zero at step 1 to full scale at step 17. We selected this ramp on Motion 04 with the readout fitted on 02–03. The underlying world had already seen Motion 04. We then refit on 02–04 before scoring.

The last command checks the original readout hash before fitting the revision. It adds eight throttle terms centered every 10 m/s from 10 through 80 m/s, squared pedal terms and features measuring changes in demand. We screened speed bands, higher-order speed terms and changes in pedal demand within Motion 02–04. We used the same 114 windows for the final readouts. The recorded commands are **requested** steering and signed pedal. The last context image is step 31 of each block. Command 31 leads to the first predicted observation at step 32.

Training uses seed 678. Forecasts use 678, 679 and 680. Each branch uses the same seed and 32-observation context as its control. Simulated changes begin at the command indexed by the origin. The signed pedal offset applies for eight steps with clipping to [−1, 1]. Every replay starts at reset and uses 20 real LC26 physics ticks per decision. The readouts never see branch outcomes before scoring.

The output directories contain the local weights, motion predictions, image prediction hashes and summary files. Compare `results.json` and `response.json` with the public copies. Differences in floating-point operations can change exact hashes.
