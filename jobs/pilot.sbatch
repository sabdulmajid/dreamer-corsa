#!/usr/bin/env bash
#SBATCH --job-name=dcorsa-pilot
#SBATCH --account=watonomous
#SBATCH --partition=compute
#SBATCH --gres=gpu:rtx_3090:1,tmpdisk:51200
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:25:00
#SBATCH --signal=B:TERM@60
set -euo pipefail
: "${DC_PROJECT_ROOT:?Set a persistent project directory}"
: "${DC_RUN_ID:?Set a unique run identifier}"
exec bash "$DC_PROJECT_ROOT/source/scripts/compute/pilot.sh"
