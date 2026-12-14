# Original LibreCorsa on a remote GPU

Use the [game guide](../../docs/RUN_GAME.md) for the commands within each stage. Run the browser and learner on the same compute node. Only the scheduler, stage logs and saved files need the network. The browser connects to a loopback web server.

The `game_*` jobs target WATcloud Slurm. Change account and GPU resource directives for other clusters. The project needs Python 3.11, Node, Chromium with system libraries, CUDA JAX and a renderer that can use the assigned GPU. Keep account details and credentials out of archives. Copy the pinned game submodule explicitly when staging a Git archive. A top-level Git archive omits submodule contents.

| Job in `jobs/` | Operation | Evidence needed for the next stage |
| --- | --- | --- |
| `game_build.sbatch` | Build the pinned original game on a CPU node | Archive hash, game build record, static file check |
| `game_pilot.sbatch` | Check Chromium, GPU assignment, JAX, save and reload | Successful pilot summary and hardware WebGL configuration |
| `game_render_probe.sbatch` | Record 50 actions and collect 128 transitions | Inspect the first frames and record an app-specific fidelity check |
| `game_collect_bootstrap.sbatch` | Collect two clean RISE laps, validate the data and train a fresh small model | Complete dataset and three native updates with a checkpoint digest |
| `game_fit_candidate.sbatch` | Fit the world model and actor, then drive on RISE | Training metrics, checkpoint digest, full attempt, video and forecasts |

Set `DC_PROJECT_ROOT` to persistent storage and choose a fresh `DC_RUN_ID` per job. These scripts expect a staged checkout in `source/`, a clean snapshot description in `source-state.json`, the separate exported app in `game-app/`, and environments under `env/venv` and `env/browsers`. Keep the game commit in `DC_GAME_COMMIT`. The build requires `DC_GAME_ARCHIVE`, its SHA-256 in `DC_GAME_ARCHIVE_SHA256`, and the static server script in `setup-source/`. The pilot checks the actual GPU. Later stages read its directory through `DC_VALIDATED_PILOT` and the inspection record through `DC_FIDELITY_CHECK`. For fitting, supply `DC_SOURCE_LEARNER`, `DC_SOURCE_CHECKPOINT_SHA256`, `DC_DEMONSTRATIONS` and `DC_DATASET_MANIFEST_SHA256`. The scripts verify that source weights and demonstrations remain unchanged.

The [measured RTX 3090 probe](../../evidence/actual-game-integration/fidelity-check-91066935.json) recorded about 16.5 transitions per wall second for collection and 5.1 with full video. Simulation still advances 25 actions per simulated second. At the measured video rate, 5,812 actions would take about 19 minutes to record, plus startup, training and prediction export. Estimate job limits from a local probe on other hardware.

## Earlier GPU pilot for the simplified environment

The jobs below concern v0.1.0. Use the `game_*` jobs above for original vehicles and circuits.

This pilot checks the actual Linux GPU software path before longer training. It
uses the pinned Python requirements, Node lock file, and vendored simulator and
Dreamer source. It does not establish driving skill.

Stage the source tree in a persistent project directory. Exclude local
`.venv*`, `.cache`, `node_modules`, `.git`, and run outputs. Keep accounts, SSH
keys, host keys, and private run ledgers outside this repository.

On the cluster login node, set the project path and a new run identifier:

```bash
export DC_PROJECT_ROOT=/path/to/persistent/project
export DC_RUN_ID=pilot-01
mkdir -p "$DC_PROJECT_ROOT/runs/$DC_RUN_ID"
squeue -u "$USER"
sbatch --test-only "$DC_PROJECT_ROOT/source/jobs/pilot.sbatch"
sbatch --parsable \
  --export=ALL,DC_PROJECT_ROOT,DC_RUN_ID \
  --output="$DC_PROJECT_ROOT/runs/$DC_RUN_ID/slurm-%j.out" \
  --error="$DC_PROJECT_ROOT/runs/$DC_RUN_ID/slurm-%j.err" \
  "$DC_PROJECT_ROOT/source/jobs/pilot.sbatch"
```

Record the actual job ID from `--parsable`. The job number printed by
`--test-only` is not a submitted job. Check for an existing project job before
submission. Never cancel jobs by account or user name.

The batch job requests one RTX 3090, two CPU cores, 16 GiB of system RAM,
50 GiB of temporary disk, and at most 25 minutes. Installation occurs inside
the allocation. The isolated Python 3.11 environment and browser are reusable.
JAX GPU memory preallocation is disabled so the browser can use the same GPU.
No host drivers or system packages are changed.

Acceptance requires all of the following:

- JAX reports a GPU and reduces a finite synthetic loss with gradient updates.
- Headless Chromium reports an NVIDIA hardware renderer. SwiftShader,
  llvmpipe, and unverified renderers fail. Read pixels must match known colors.
- The native Dreamer debug model performs three updates and saves a checkpoint.
- The same learner performs three updates using real LibreCorsa camera images.

The browser tries two explicit Linux graphics configurations. Both failing is
an environment failure. Inspect `webgl.json` before any retry. Do not replace
the GPU requirement with a software renderer and report success.

Logs, framework outputs, checkpoints, dependency versions, and GPU samples are
saved during the run. GPU memory is sampled every two seconds; the maximum is
a sampled peak, not a guarantee that a shorter spike did not occur.

```bash
sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed,MaxRSS,AllocTRES
python scripts/compute/summarize_run.py /path/to/run --out pilot-results.json
```

The exported JSON omits account paths, host names, and GPU identifiers. Keep
the full private logs for diagnosis. Inspect all required artifacts and the
scheduler exit status before calling the pilot complete. Count failed jobs
against the aggregate GPU budget. Continue useful CPU work while a job queues;
do not submit duplicate work to another provider.

## Bounded actor-only imitation trial

`jobs/behavior_clone.sbatch` runs one trial with a 20-minute limit. It requests
an RTX 3090 shard with 6,144 MiB, two CPU cores, 16 GiB RAM, and 50 GiB temporary
disk. The JAX memory fraction is 0.18. The isolated environment must already
pass the GPU and browser pilot.

Use a stopped source learner and an existing, validated TRAIN demonstration
dataset. Set these environment variables before submission:

```bash
export DC_PROJECT_ROOT=/path/to/persistent/project
export DC_RUN_ID=bc-01
export DC_SOURCE_LEARNER=/path/to/stopped/source/learner
export DC_SOURCE_CHECKPOINT_SHA256=VERIFIED_SOURCE_CHECKPOINT_DIGEST
export DC_DEMONSTRATIONS=/path/to/validated/train/demonstrations
export DC_DATASET_MANIFEST_SHA256=VERIFIED_DATASET_MANIFEST_DIGEST
export DC_NATIVE_UPDATES=4089
export DC_BC_UPDATES=1000
```

The script measures the source actor with mean actions on the train and
validation tracks. It then copies the complete learner to a new directory and
runs behavior cloning on frozen Dreamer features. Only actor weights change.
The gate checks that the native update count and frozen state stay unchanged.
The cloned actor is tested with sampled and mean actions in separate outputs.
Each setting has three fixed-start train episodes and three validation episodes.
The held-out test track is not used.

The script hashes every original learner file before the trial and verifies
those hashes after each phase. It also checks the demonstration manifest digest.
The existing source evaluation with sampled actions remains the paired baseline
for that readout. Do not compare one readout against the other without naming
that difference. Fitting loss on demonstrations is not driving performance.

Use the same `sbatch --test-only` and `--parsable` procedure shown above, with
`jobs/behavior_clone.sbatch` and all required variables exported. A timeout keeps
the saved artifacts for review. The script does not extend the allocation or
submit another job.

## Recovery-data imitation trial

`jobs/recovery_bc.sbatch` uses the same 20-minute allocation and actor-only
checks. It first collects ten new TRAIN episodes. The reference controller
receives alternating steering disturbances of 0.25 for 12 actions every 125
actions, after a 25-action warm-up. The collector has an eight-minute cap.
At least five strict reference laps and all ten completed attempts are required
before fitting starts. Every forced action has an explicit exclusion mask.
Forced actions remain in the recorded recurrent history but are not imitation
targets. The learner validates the masks against the recorded state sidecars.

Set `DC_PRIOR_BC_UPDATES=1000` for the reviewed source and `DC_BC_UPDATES=1000`
for this stage. The resulting cumulative BC count must be 2,000; native Dreamer
updates must remain 4,089. The source learner must be stopped. The new data and
copied learner are stored under the new run directory. A new, separate Adam
optimizer is used for this fitting stage, as recorded in its provenance.

This job reuses the source checkpoint's existing sampled-action and mean-action
train/validation results as baselines. It does not rerun those baselines. Both
readouts are evaluated again after fitting, with three episodes per split.
The test track remains unused. No further job is submitted automatically.

## Frozen held-out test

`jobs/evaluate_test.sbatch` evaluates one fixed checkpoint without training. It
uses the same 20-minute, 6,144 MiB RTX 3090 shard allocation. Set the project,
new run ID, stopped source learner, and verified source checkpoint digest.
The source checkpoint for this protocol has 4,089 native updates and 2,000
cumulative actor imitation updates.

The script records the protocol before the first test episode. Mean actions
are primary, selected from validation. Sampled actions are secondary. Each
readout receives three fixed-start episodes on `rect_test_1001`, with environment
seeds 0, 100000, and 200000 and the established policy random-number schedule.
The horizon is 3,000 actions. Prediction windows start at actions 0, 200, 400,
600, and 1000; windows beyond the recorded episode are marked unavailable.

All six attempts are retained. The source learner is hashed before evaluation
and verified after each readout. The final gate checks the exact checkpoint,
readout, update counts, seeds, track split, and absence of training writes.
No training, test tuning, or outcome-selected retry is part of this job.
