#!/usr/bin/env bash
#SBATCH --job-name=dcorsa-game-setup
#SBATCH --account=watonomous
#SBATCH --partition=compute
#SBATCH --gres=tmpdisk:51200
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
set -euo pipefail
: "${DC_PROJECT_ROOT:?Set persistent project directory}"
exec bash "$DC_PROJECT_ROOT/setup-source/game_setup.sh"
