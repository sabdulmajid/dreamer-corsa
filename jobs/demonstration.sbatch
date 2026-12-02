#!/usr/bin/env bash
#SBATCH --job-name=dcorsa-demo
#SBATCH --account=watonomous
#SBATCH --partition=compute
#SBATCH --gres=shard:rtx_3090:6144,tmpdisk:51200
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --signal=B:TERM@90
set -euo pipefail
: "${DC_PROJECT_ROOT:?Set the persistent project directory}"
: "${DC_RUN_ID:?Set a new run identifier}"
exec bash "$DC_PROJECT_ROOT/source/scripts/compute/demonstration.sh"
