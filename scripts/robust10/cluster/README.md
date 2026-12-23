# Repeat the RISE comparison on WATcloud

The [test plan](../../../evidence/robust10/plan.json) pairs four drivers on the same 11 schedules and three fits. One schedule is clean. Each of the other ten contains four camera faults. A driver gets no fault labels.

Each array task runs 12 trials in sequence. For array index *i*, the schedule numbers for fits 367, 368 and 369 are *i*, *i* + 4 and *i* + 8, modulo 11. The four drivers stay together on one GPU for each pair of fit and schedule. [The worker](worker.py) rotates driver order and starts a new Python process and Chrome session per trial.

## Prerequisites

Use a validated LC26 export from the [original game workflow](../../compute/README.md). Set `DC_BASE` to the project directory on shared cluster storage. The launcher expects these existing items.

- `evaluation-project/env` contains the Python environment, Chromium and browser dependencies.
- `evaluation-project/source` contains the installed Node packages and pinned LibreCorsa checkout.
- `evaluation-project/game-app` contains the static production export and `game-build.json`. The sibling file `evaluation-project/source-state.json` records the game revision.
- `runs/game-pilot-02` and `runs/game-render-01` hold the validated hardware pilot and visual checks. Set the two paths in [job.sbatch](job.sbatch) to your corresponding runs if they differ.

The [shared runtime](../../compute/game_runtime.sh) checks those records before serving the export on a loopback port unique to the job. Each task has its own locks, server, cache and logs. The export and dependencies remain read-only. The launcher checks both copies of the RISE track data. The [browser check](../../compute/verify_gpu_assignment.mjs) matches the Chrome GPU process to the NVIDIA device assigned by Slurm.

## Staging and submission

Start in a clean checkout containing this study. Supply a new `STAGE` directory and the `WEIGHTS` directory with the [frozen files](../../../evidence/robust10/freeze.json). These commands assume both the checkout and weights are available on the cluster. You can also stage locally and copy the directory to the cluster before creating the two symbolic links.

```sh
set -eu
umask 077
mkdir "$STAGE"
mkdir "$STAGE"/{workers,live,logs,src,weights}
git archive HEAD python scripts vendor/dreamerv3 package.json evidence/robust10 \
  evidence/memory9/replay.json | tar -xf - -C "$STAGE/src"
cp "$WEIGHTS"/{full-367.npz,full-368.npz,full-369.npz,robust-v1.npz} "$STAGE/weights/"
cd "$STAGE"
python3 -c 'import json; print(json.load(open("src/evidence/robust10/freeze.json"))["source_commit"])' > source-commit.txt
find src weights source-commit.txt -type f -print0 | sort -z | xargs -0 sha256sum > checksums.txt
ln -s "$DC_BASE/evaluation-project/source/node_modules" src/node_modules
ln -s "$DC_BASE/evaluation-project/source/vendor/librecorsa" src/vendor/librecorsa
export DC_BASE
job=src/scripts/robust10/cluster/job.sbatch
test -z "$(squeue -h -u "$USER" --name=corsa10-drive)"
test ! -e submission
sbatch --test-only "$job"
sbatch --parsable "$job" | tee submission
```

Before the array, test one short allocation with the same static runtime and use `--smoke` in [the trial script](../drive.py). The study first checked 240 steps with the released visual policy using [pilot.py](pilot.py) and the original `lc26-rise-v1.npz`. The next two jobs used the planned allocation for 25-step checks with the fallback and memory drivers.

Each production task requests three CPUs, 8 GiB of RAM, a 3 GiB RTX 3090 shard, 4 GiB of temporary storage and 90 minutes. Chrome uses the GPU. JAX inference uses the CPU. Graphics memory sampled every five seconds can miss short peaks. Measurements from the runtime’s GPU-wide monitor also include unrelated work on a shared device.

Each attempt writes a result and compressed trace under `live/`. Keep the private browser process records and job telemetry out of Git. The worker rejects an existing trial directory. Preserve all driving failures. For an infrastructure interruption, identify unexecuted attempts from the logs before scheduling any recovery. Use the [study verifier](../verify.py) to check the full matrix.
