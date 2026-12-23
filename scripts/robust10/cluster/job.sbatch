#!/bin/bash
#SBATCH --job-name=corsa10-drive
#SBATCH --account=watonomous
#SBATCH --partition=compute
#SBATCH --array=0-10
#SBATCH --gres=shard:rtx_3090:3072,tmpdisk:4096
#SBATCH --cpus-per-task=3
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --output=logs/trial-%A-%a.log
#SBATCH --signal=B:TERM@90
set -euo pipefail
umask 077
: "${DC_BASE:?Set the validated project directory with the static LC26 build}"
root="$PWD"
case "$SLURM_ARRAY_TASK_ID" in [0-9]|10) ;; *) exit 64 ;; esac
sha256sum --quiet -c checksums.txt
export DC_PROJECT_ROOT="$root/workers/$SLURM_JOB_ID"
mkdir "$DC_PROJECT_ROOT"
ln -s "$root/src" "$DC_PROJECT_ROOT/source"
for component in env game-app source-state.json; do
    ln -s "$DC_BASE/evaluation-project/$component" "$DC_PROJECT_ROOT/$component"
done
export DC_RUN_ID="batch" DC_GAME_COMMIT=910669354127b71c3905c8cae0d31aefb695532a
export DC_FIDELITY_CHECK="$DC_BASE/runs/game-render-01/fidelity-check.json"
export DC_VALIDATED_PILOT="$DC_BASE/runs/game-pilot-02"
export DC_TRACK_FILE="$root/src/vendor/librecorsa/public/tracks/rwanda_official_short/track_data.json"
export DC_SOURCE_COMMIT="$(cat source-commit.txt)"
export JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
# Use the same static production game as the original hardware pilot.
track_hash=3ca057f78bc6d5e0f217873cc8fa38e4809f932cc318c12097e7612571b9b79a
printf '%s  %s\n' "$track_hash" "$DC_TRACK_FILE" "$track_hash" \
    "$DC_PROJECT_ROOT/game-app/out/tracks/rwanda_official_short/track_data.json" | sha256sum --quiet -c -
source "$root/src/scripts/compute/game_runtime.sh"
export PYTHONPATH="$source_dir/python:$source_dir"
run_python -B -u -m scripts.robust10.cluster.worker "$root" "$SLURM_ARRAY_TASK_ID"
