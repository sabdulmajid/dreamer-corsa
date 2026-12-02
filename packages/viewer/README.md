# Recorded evidence viewer

This viewer serves saved evaluation artifacts. It needs no model server, cluster account, or GPU during playback. It does not control a live simulator.

First use the [learner commands](../../python/README.md) to evaluate a real simulator checkpoint with video and predictions enabled. Then render the saved car poses at presentation resolution:

```sh
PYTHONPATH=python python scripts/evidence/render_replay.py \
  runs/oval-eval/episode-000
```

The command checks that the episode used external agent control and has a continuous sequence of exact simulation steps. It reads policy-camera pixels from the saved trajectory. The spectator frames use original presentation geometry and saved authoritative poses. It does not rerun physics or alter actions. Each frame shows the checkpoint, time, controls, and progress.

Repeat the command for other episodes that need a spectator video. Package the complete evaluation directory into a new empty destination:

```sh
python scripts/evidence/package_viewer.py runs/oval-eval \
  --output runs/recorded-viewer \
  --interpretation 'Describe the measured result and its limits here.'

python scripts/evidence/serve.py runs/recorded-viewer --port 8788
```

Open `http://127.0.0.1:8788`. The included server supports byte ranges, which browsers need for reliable video seeking. Direct `file://` loading is not supported because the viewer fetches its JSON manifest. The static files can also be served by GitHub Pages or another static host with byte-range support.

The package includes continuous drive videos, short prediction videos, result records, saved states, raw evaluation arrays (`trajectory.npz`), and file hashes. Large training replay and checkpoint files are excluded from this bounded viewer package. Publish a compatible checkpoint separately and record its hash.

The prediction clip has its own playback timeline. It shows an observed reconstruction period followed by an open-loop prediction under the same recorded actions. Its metadata records the absolute episode steps. It must not be presented as a prediction of the entire lap.

Follow [the evidence rules](../../docs/EVIDENCE.md). A valid lap requires strict completion fields. An untrained or lightly updated checkpoint must have an explicit limitation statement. Include failed evaluation attempts in the result table.
