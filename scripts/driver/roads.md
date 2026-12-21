# Drive the four generated roads

Run the LC26 in a new headless Chrome session. The game computes every physics tick. You can try the same bend with different driving settings and compare their telemetry.

Run these commands from a recursive checkout after [installing the driver](../../README.md).

```sh
make setup
make roads DRIVER_ARGS="--smoke"
make roads
```

The short check uses Arc Park for 25 decisions. The default full attempt uses road-edge guidance on North Loop. Use Chrome with hardware WebGL and H.264 WebCodecs support. The launcher uses the existing [isolated game session](../transfer6/drive.mjs) with the teacher disabled. It serves the track and game files from memory. No local game server or hosted circuit is required.

## Choose the road and driver

| `--road` | Circuit | Role in the original study |
| --- | --- | --- |
| `arc-park` | Arc Park | Training |
| `switchback` | Switchback | Training |
| `north` | North Loop | Test |
| `south` | South Loop | Test |

```sh
make roads DRIVER_ARGS="--road south --driver edges"
make roads DRIVER_ARGS="--road north --driver edges-fast"
make roads DRIVER_ARGS="--road switchback --driver adaptive"
make roads DRIVER_ARGS="--road arc-park --driver adjusted"
make roads DRIVER_ARGS="--road north --driver baseline"
```

- **edges** reads grass and asphalt, then limits its speed target. This setting uses the [frozen road coefficients](../../evidence/transfer/calibration.json).
- **edges-fast** raises the cruising target by 2 m/s before applying the same bend correction and speed limits. It is a [follow-up experiment](../../evidence/matrix8/pace/plan.json) on known roads.
- **adjusted** uses the RISE speed adjustment.
- **baseline** uses the original RISE camera settings.
- **adaptive** checks the image for gray pavement between green shoulders. It chooses between the adjusted camera and the original road-edge settings. [Selection rule](../../evidence/guidance8/plan.json)
- **adaptive-fast** uses the same image test with the 1.08 camera and the faster road-edge settings. [Test conditions](../../evidence/guidance8/fast/plan.json)

All settings use [the same Dreamer world model and actor](../../docs/MODEL.md). Only the camera estimates and target speeds differ. A collision is a valid experimental outcome. Check the [original first attempts](../../evidence/transfer/README.md) before interpreting a repeat run.

## Read the results

Each attempt creates a timestamped directory under `runs/`. Open `result.json` for the native lap timer, peak speed, distance, contact, track limits and reason for stopping. The file `controls.jsonl` records each applied request with the speed before that command. The road command saves telemetry only. [Published videos with sound](../../evidence/transfer/README.md#test-results) show the original attempts.

Both seeds are 1. The car starts at 5 m/s. A clean lap requires a valid finish and zero contact or time off track from reset. A failed full drive exits with code 2 from Python after saving the result. A successful short check stops at one simulated second and claims no lap. These are repeat evaluations of known layouts. Timing and actions can vary with hardware.

## Offline use

The first run downloads the [four-road pack](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.8.0/lc26-roads-v1.zip) to `runs/weights/`. The pack contains the exact generated meshes, track data, layout sources and manifests. The original geometry and layout sources carry the included CC0-1.0 license. The [converter](../variants/generate.py) uses the pinned game revision. The driver checks the ZIP's SHA-256 digest before reading the selected road.

```text
b1fe8484d9e33efb3f85e74ef2ecc220eec6c540e565d209cd7d4faefb124033  lc26-roads-v1.zip
```

With the dependencies already installed, you can supply the ZIP and [weights](export_report.md) directly.

```sh
make roads DRIVER_ARGS="--archive /path/lc26-roads-v1.zip --weights /path/lc26-rise-v1.npz"
```
