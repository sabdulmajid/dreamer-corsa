# Recorded evidence viewer

This viewer serves saved evaluation artifacts. It needs no model server, cluster account, or GPU during playback. It does not control a live simulator.

For the built-in LC26, use the [original-game guide](../../docs/RUN_GAME.md) and annotate each episode. Then package the complete recording.

```sh
PYTHONPATH=python python scripts/evidence/annotate_game.py runs/visual-rise/episode-000
python scripts/evidence/package_viewer.py runs/visual-rise \
  --output runs/visual-viewer --interpretation 'RISE is the training course. This run tests closed-loop driving there.'
```

Open `runs/visual-viewer/index.html` directly. The page contains the presentation data. It reads the recordings from the adjacent episode folders. Keep those folders with the page. The original game canvas and model inputs come from the recorded drive. Choose a prediction window to seek to its start. The raw state and trajectory files are for local verification.

## Earlier simplified experiment

Use the [earlier learner commands](../../python/README.md) to evaluate a simplified simulator checkpoint. Then render the saved car poses at presentation resolution.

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

Open `http://127.0.0.1:8788`. The optional local server supports byte ranges for video seeking. Use it if the browser restricts direct file access.

The package includes continuous drive videos, short prediction videos, result records, saved states, raw evaluation arrays (`trajectory.npz`), and file hashes. Large training replay and checkpoint files are excluded from this bounded viewer package. Publish a compatible checkpoint separately and record its hash.

The prediction clip has its own playback timeline. It shows an observed reconstruction period followed by an open-loop prediction under the same recorded actions. Its metadata records the absolute episode steps. It must not be presented as a prediction of the entire lap.

Follow [the evidence rules](../../docs/EVIDENCE.md). A valid lap requires strict completion fields. An untrained or lightly updated checkpoint must have an explicit limitation statement. Include failed evaluation attempts in the result table.
