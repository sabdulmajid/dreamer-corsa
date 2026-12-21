# Drive the LC26

Watch the trained driver brake for the West Hill Hairpin or test the same driver on another road. The original LibreCorsa browser game supplies the car, track, camera, physics and lap timer. Python runs Dreamer and sends controls. The driver gets no map or lap clock.

[Project](../../README.md) · [Model and training](../../docs/MODEL.md) · [Four other circuits](roads.md) · [Weight checks](export_report.md) · [GitHub release](https://github.com/sabdulmajid/dreamer-corsa/releases/tag/v0.8.0)

## First drive

We tested on an Apple M2 Mac with Python 3.11 and Chrome. Install Git, Make, Python 3.11, Node.js with npm, and Chrome with hardware WebGL. Use Node 24 for the game. The setup also installs a local Node 24 binary. The Linux CPU installation path is unverified. These commands use a Unix shell.

```sh
git clone --recurse-submodules https://github.com/sabdulmajid/dreamer-corsa.git
cd dreamer-corsa
make setup
make smoke
make demo
```

`make setup` creates `.venv-driver`, installs missing dependencies and checks the [weights](export_report.md) against their SHA-256 digest. No GitHub account or CUDA installation is needed. Use a clean game checkout. If you cloned without the game, run `git submodule update --init --recursive`. The GitHub source ZIP omits this submodule.

`make smoke` drives for one simulated second. Look for **Short check complete**. Then `make demo` opens Chrome and runs the full attempt. The first compilation can take a minute. Keep the window open. The terminal prints speed every ten simulated seconds. The game waits for the driver at each step. Simulation time can advance more slowly than real time.

## Try a different setup

| Command | What you get |
| --- | --- |
| `make forecast` | [Compare the next 32 game frames with Dreamer’s prediction](predict.md) |
| `make evaluate` | RISE Short with no visible window, using the 1.04 setting |
| `make demo DRIVER_ARGS="--driver gain-1.08"` | The RISE setting in the [1:46.518 film](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.8.0/rise-1.08.mp4) |
| `make evaluate DRIVER_ARGS="--driver gain-1.12 --record"` | The [1:45.766 setting](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.8.1/rise-1.12-gpu.mp4) with a silent recording of the game canvas. This setting also [failed on a Mac](../../evidence/speed8/README.md#why-keep-the-112-failure). |
| `make evaluate DRIVER_ARGS="--driver baseline --seed 2"` | Original learned speed estimate and a different random seed |
| `make roads` | North Loop with the original road-edge estimate, in headless Chrome |
| `make roads DRIVER_ARGS="--road south --driver edges-fast"` | South Loop with a 2 m/s higher cruise target |
| `make evaluate DRIVER_ARGS="--driver adaptive"` and `make roads DRIVER_ARGS="--driver adaptive"` | The same camera selection rule in both environments |
| `make evaluate DRIVER_ARGS="--driver adaptive-fast"` and `make roads DRIVER_ARGS="--driver adaptive-fast"` | The same image rule with the 1.08 camera and the 31.85 m/s cruise setting |
| `make check` | Check the published records with Python 3.11. No installation, browser or model run is required. |

The [RISE settings](../../evidence/speed8/plan.json) multiply the difference between the learned speed target and 72 km/h. For example, the 1.08 setting changes 252 km/h to 266.4 km/h. The multiplier does not apply directly to the throttle or the car's speed. The [road settings](roads.md) estimate bends from the boundary between pavement and grass. The [adaptive rule](../../evidence/guidance8/plan.json) uses the original 1.04 and road-edge settings.

## Inspect a run

Open the new directory printed under `runs/`. Each run creates a separate folder.

- **result.json** records the outcome, timer, contact, time off track and driver identity. RISE uses `clean_lap` and `lap_ms`. Generated roads use `native_valid_lap` and `native_lap_ms`. A clean lap requires a valid game finish with zero contact and zero time off track since reset. The lap timer excludes the approach.
- **controls.jsonl** pairs the speed before each decision with the requested steering and pedal command. A positive pedal requests throttle. A negative pedal requests braking.
- **native-canvas.mp4** appears only with `--record` on RISE. It contains one frame per decision and the last frame. The published films add instruments and [engine audio](../showcase/AUDIO.md) from a separate replay.

A failed full attempt saves its result and exits with an error. Keep it when comparing drivers. A short check with `--steps 25` on RISE or `--smoke` on the generated roads cannot establish a lap time. A fresh drive can differ from a recorded run even with the same settings. [Local measurements](../../evidence/demo/README.md) explain the timing and limits.

## Troubleshooting

- **Chrome cannot start.** Set `CORSA_CHROME_PATH` to the full path of the executable. Check that hardware acceleration works. Headless Chrome still renders the 3D game.
- **RISE server stops.** Run one RISE session per checkout. Inspect `server.log` and `driver.log` in the run directory.
- **No network after setup.** Cache the road pack with `make roads DRIVER_ARGS="--smoke"` while online. The commands check the cached files in `runs/weights/` on every use. You can supply the two downloaded files [by path](roads.md#offline-use).

The bridge disables the online reporting endpoint. These runs remain local. [Research interface](../../docs/ACTUAL_GAME.md) · [Manual setup and training](../../docs/RUN_GAME.md)
