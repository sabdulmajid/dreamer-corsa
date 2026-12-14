#!/usr/bin/env bash
#SBATCH --job-name=dcorsa-native-data-check
#SBATCH --account=watonomous
#SBATCH --partition=compute
#SBATCH --gres=tmpdisk:1024
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:05:00
set -euo pipefail
: "${DC_PROJECT_ROOT:?Set persistent project directory}"
exec bash "$DC_PROJECT_ROOT/source/scripts/compute/game_validate_data.sh"
