#!/usr/bin/env bash
#SBATCH --job-name=dcorsa-cache-check
#SBATCH --account=watonomous
#SBATCH --partition=compute
#SBATCH --gres=tmpdisk:1024
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:02:00
set -euo pipefail
: "${DC_PROJECT_ROOT:?Set the persistent project directory}"
export JAX_PLATFORMS=cpu
"$DC_PROJECT_ROOT/env/venv/bin/python" \
  "$DC_PROJECT_ROOT/source/scripts/compute/cache_smoke.py" \
  --cache-dir "$DC_PROJECT_ROOT/cache/jax-cache-probe" \
  --out "$DC_PROJECT_ROOT/runs/cache-check/cache.json"
