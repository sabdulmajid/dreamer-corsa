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
