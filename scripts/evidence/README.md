# Audit an original-game evaluation

Use `audit_game.py` to check saved actor actions, original game images, native lap records, and source identity. It does not run the actor or game. A failed lap can pass the integrity checks. Only a valid, fully supported learned lap sets `lap_claim_ready` to `true`.

These commands also apply to a local Mac evaluation against a Next development server. The server must run the clean, pinned original game. A static export is not required. Do not use the earlier separate renderer or privileged reference datasets as learned-driving evidence.

## Evidence to retain

Use the Python environment described in [the learning guide](../../python/README.md). The auditor needs NumPy, PyAV, and Pillow. Run commands from the project root.

For each evaluation, retain:

- The exact checkpoint directory containing `agent*.pkl`, its learner `run.json`, and the full `evaluation/` directory.
- Each episode's `trajectory.npz`, `states.json`, and `result.json`.
- The continuous `native-canvas.mp4`, `native-canvas.json`, and `native-canvas-frames.jsonl`. Retain the lossless `native-start.png` and `native-end.png`, plus `native-midlap.png` when produced. Do not evaluate with `--no-video` for a public lap claim.
- The exact clean project archive and its `source-state.json`. Before evaluation, set `DC_SOURCE_STATE_FILE` to this manifest. Ordinary worktree provenance does not include the archive hash.
- The exact app source archive and a matching app runtime manifest. Keep the server launch record and source checks. Do not change the app while the episode runs.

The project manifest needs `schema_version: 1`, the full `project_commit`, `simulator_commit`, and `dreamer_commit`, `project_has_uncommitted_changes: false`, and `snapshot_sha256` for the actual project archive. The evaluation must record those same values. Never revise saved evaluation provenance after the run to make it pass.

For a local development server, the app runtime manifest passed through `--app-build` needs:

| Field | Value to record |
| --- | --- |
| `kind` | `actual_app_development_runtime` |
| `app_commit` | Exact original-game source commit |
| `archive_sha256` | SHA256 of the retained app archive |
| `next_public_online_api` | Empty string, from the actual server launch |
| `next_public_hosted_content` | `0`, from the actual server launch |
| `app_has_uncommitted_changes` | `false`, after checking the source tree |
| `runtime` | `next_dev`; include the launch command and source-check method |

Do not invent a production build ID for a development server. The auditor checks the app commit, archive hash, and disabled online API. The extra runtime fields preserve the launch evidence for review; the auditor does not inspect a running server. A runtime manifest alone does not prove which process supplied the images.

The current TRAIN app is `910669354127b71c3905c8cae0d31aefb695532a`. Its normal controlled route is `http://127.0.0.1:3017/play?sim=main&lc26engine=rigid&track=rwanda_official_short&research=1`. Use the same source and profile when evaluating the checkpoint. Do not restart an active server just to run this offline audit.

## Native capture and lap audit

Set these paths to the retained artifacts. `AUDIT_CHECKPOINT` must identify one exact checkpoint, not its parent `ckpt/` directory.

```sh
AUDIT_RUN=/absolute/path/to/retained-run
AUDIT_CHECKPOINT=/absolute/path/to/learner/ckpt/exact-checkpoint
AUDIT_PROJECT_ARCHIVE=/absolute/path/to/project.tar
AUDIT_APP_ARCHIVE=/absolute/path/to/original-game.tar
AUDIT_APP_MANIFEST=/absolute/path/to/local-next-app.json

python scripts/evidence/audit_game.py \
  --evaluation "$AUDIT_RUN/evaluation" \
  --checkpoint "$AUDIT_CHECKPOINT" \
  --training-run "$AUDIT_RUN/learner/run.json" \
  --source-manifest "$AUDIT_RUN/source-state.json" \
  --source-archive "$AUDIT_PROJECT_ARCHIVE" \
  --app-build "$AUDIT_APP_MANIFEST" \
  --app-archive "$AUDIT_APP_ARCHIVE" \
  --output "$AUDIT_RUN/native-audit.json"
```

The learner metadata can live elsewhere; change `--training-run` to the exact metadata for this checkpoint. Add `--require-lap` when the required outcome is a verified learned lap. That option writes the report and exits with an error if no qualifying lap exists. Keep failed attempts and their reports.

The checks require the original LC26 and circuit assets, the native T-cam, High graphics, ready physical sky with cloud seed zero, and no fallback geometry. They check the 40 ms action clock, every set of 20 native physics ticks, actual requested actions, disabled privileged control paths, continuous route progress, and native lap sectors and timing. They also compare every saved policy RGB hash and all retained lossless native snapshots.

`--allow-legacy-sky` exists only for older software-debug traces. Such a trace cannot qualify as a final learned-lap result, even when its integrity checks pass. Do not use this option for new runs.

## Audit an annotated video separately

First create the presentation from the retained original capture. This command does not render a replacement scene or rerun physics.

```sh
PYTHONPATH=python python scripts/evidence/annotate_game.py \
  "$AUDIT_RUN/evaluation/episode-000" \
  --output "$AUDIT_RUN/evaluation/episode-000/annotated-native.mp4"
```

Run the native audit command again with `--annotation-name annotated-native.mp4` and a new output report. For a multi-episode evaluation, create that same filename inside every episode directory first. The annotation audit checks frame count, timestamps, retained source hashes, the original-video region, and the inset made from exact policy pixels. A presentation cannot change the lap outcome.

The MP4 is lossy. The auditor can recompute raw full-resolution RGB hashes only for retained PNGs. It checks every decoded video frame's size, time, and count, but cannot recover unretained original RGB bytes from the MP4. The report states this limit. It also does not rerun the actor from the checkpoint.

## Frozen held-out test

Use the same command with `--frozen-protocol /absolute/path/to/original-freeze.json`. The run must retain its exported `frozen-test-protocol.json` and `heldout-app-source.json`. Preserve the selected RISE development result at the relative path recorded in the original freeze file.

For the declared `spielberg_inner_test_v1` profile, the auditor uses the separate app pin `47db3940edf4cdb6ff3582a185070c948f8a32ac`, exact verified source/asset hashes, the frozen checkpoint and selection record, and `checkpoint_unchanged: true`. The project submodule still identifies the TRAIN app. Do not replace that identity with the test app commit. Keep all predeclared test attempts, including failures.

## Compare prediction accuracy and export the results

Use the game directory for the corresponding track. Keep the episodes in their original order. This command checks the audit identity and trajectory hashes. It checks prediction inputs against the saved camera pixels and actions. Its public output includes aggregate numbers and hashes. Keep the original records for local review.

```sh
PYTHONPATH=python python scripts/evidence/results_table.py \
  --evaluation "$AUDIT_RUN/evaluation" --audit "$AUDIT_RUN/native-audit.json" \
  --public vendor/librecorsa/public --output "$AUDIT_RUN/metrics.json"
```

Each forecast uses 32 future images. The first element in each error array measures the first 40 ms. The last measures 1.28 seconds. Each value averages all RGB channels, pixels and complete windows at that horizon within one attempt. The arrays use 0–255 channel values. MAE is the mean absolute error. MSE is the mean squared error. Lower values indicate a closer match. A missing window has no score.

To export the corresponding half-speed comparison, use the original episode directory.

```sh
PYTHONPATH=python python scripts/evidence/game_forecasts.py \
  "$AUDIT_RUN/evaluation/episode-000" --output "$AUDIT_RUN/futures.mp4"
```

The result file also reports reconstruction error over the observed part of the same windows. This checks how much image detail the model keeps when it has access to the camera.

To check how much the visual actor responds to each input, run the following command with a trusted learner. It restores the model and recomputes its means from saved RISE observations. It never advances the game.

```sh
PYTHONPATH=python python scripts/evidence/actor_sensitivity.py \
  --run "$AUDIT_RUN/learner" --episode "$AUDIT_RUN/evaluation/episode-000" \
  --output "$AUDIT_RUN/input-sensitivity.json"
```
