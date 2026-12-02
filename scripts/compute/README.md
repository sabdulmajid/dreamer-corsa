# GPU pilot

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
