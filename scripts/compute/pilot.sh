#!/usr/bin/env bash
# Run only inside a scheduler allocation. Paths and user names stay external.
set -euo pipefail
: "${SLURM_JOB_ID:?Run inside a GPU allocation}"
: "${DC_PROJECT_ROOT:?Set persistent project directory}"
: "${DC_RUN_ID:?Set unique run identifier}"
source_dir="$DC_PROJECT_ROOT/source"
env_dir="$DC_PROJECT_ROOT/env"
run_dir="$DC_PROJECT_ROOT/runs/$DC_RUN_ID"
mkdir -p "$run_dir" "$env_dir" "$DC_PROJECT_ROOT/cache"
exec 9>"$DC_PROJECT_ROOT/.pilot.lock"
flock -n 9 || { echo 'Another project pilot holds the lock.' >&2; exit 73; }
exec > >(tee -a "$run_dir/pilot.log") 2>&1
export XDG_CACHE_HOME="$DC_PROJECT_ROOT/cache"
export UV_CACHE_DIR="$DC_PROJECT_ROOT/cache/uv"
export UV_PYTHON_INSTALL_DIR="$env_dir/python"
export UV_PYTHON_BIN_DIR="$env_dir/bin"
export PLAYWRIGHT_BROWSERS_PATH="$env_dir/browsers"
export PIP_CACHE_DIR="$DC_PROJECT_ROOT/cache/pip"
export npm_config_cache="$DC_PROJECT_ROOT/cache/npm"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$DC_PROJECT_ROOT/cache/jax"
export JAX_COMPILATION_CACHE_MAX_SIZE=4294967296
mkdir -p "$JAX_COMPILATION_CACHE_DIR"
chmod 700 "$JAX_COMPILATION_CACHE_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export DC_RUN_DIR="$run_dir"
date -u +'%Y-%m-%dT%H:%M:%SZ' > "$run_dir/start-time.txt"
printf '%s\n' "$SLURM_JOB_ID" > "$run_dir/job-id.txt"
hostname > "$run_dir/hostname.txt"
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv > "$run_dir/gpu.csv"
nvidia-smi --query-gpu=timestamp,uuid,memory.used,utilization.gpu --format=csv -l 2 > "$run_dir/gpu-samples.csv" &
monitor_pid=$!
cleanup() { kill "$monitor_pid" 2>/dev/null || true; }
trap cleanup EXIT
cat "$run_dir/gpu.csv"
cd "$source_dir"
if [[ ! -x "$env_dir/bootstrap/bin/python" ]]; then python3 -m venv "$env_dir/bootstrap"; fi
"$env_dir/bootstrap/bin/python" -m pip install --disable-pip-version-check uv==0.9.8
uv="$env_dir/bootstrap/bin/uv"
"$uv" python install 3.11.14
if [[ ! -x "$env_dir/venv/bin/python" ]]; then "$uv" venv --python 3.11.14 "$env_dir/venv"; fi
"$uv" pip install --python "$env_dir/venv/bin/python" -r python/requirements.txt
"$uv" pip freeze --python "$env_dir/venv/bin/python" > "$run_dir/python-freeze.txt"
"$env_dir/venv/bin/python" scripts/compute/jax_smoke.py --out "$run_dir/jax.json"
node_lock_hash="$(sha256sum package-lock.json | cut -d' ' -f1)"
if [[ ! -x node_modules/node/bin/node || ! -f "$env_dir/node-lock.sha256" ]] || \
   [[ "$(cat "$env_dir/node-lock.sha256" 2>/dev/null)" != "$node_lock_hash" ]]; then
  npm ci --no-audit --no-fund
  printf '%s\n' "$node_lock_hash" > "$env_dir/node-lock.sha256"
fi
node_bin="$source_dir/node_modules/node/bin/node"
[[ -x "$node_bin" ]] || node_bin="$(command -v node)"
"$node_bin" --version > "$run_dir/node-version.txt"
"$node_bin" node_modules/playwright-core/cli.js install chromium
"$node_bin" -e 'import("playwright-core").then(({chromium})=>console.log(chromium.executablePath()))' > "$run_dir/chrome-path.txt"
export CORSA_CHROME_PATH="$(cat "$run_dir/chrome-path.txt")"
export LD_LIBRARY_PATH="$env_dir/browser-libs/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
bash scripts/compute/chrome_dependencies.sh
"$node_bin" scripts/compute/webgl_smoke.mjs --out "$run_dir/webgl.json"
export CORSA_CHROME_ARGS="$("$node_bin" --input-type=module -e 'import fs from "node:fs"; const d=JSON.parse(fs.readFileSync(process.argv[1],"utf8")); console.log(JSON.stringify(d.attempts.find(a=>a.hardware).args));' "$run_dir/webgl.json")"
"$node_bin" packages/sensor-renderer/build.mjs
if [[ -f python/corsa_learning/train.py ]]; then
  PYTHONPATH=python "$env_dir/venv/bin/python" -m corsa_learning.train \
    --backend mock --model debug --platform cuda --steps 128 --max-updates 3 \
    --logdir "$run_dir/dreamer-smoke"
  PYTHONPATH=python "$env_dir/venv/bin/python" -m corsa_learning.train \
    --backend sim --tracks oval_train_001 --model debug --platform cuda \
    --steps 128 --max-updates 3 --logdir "$run_dir/dreamer-sim-smoke"
fi
date -u +'%Y-%m-%dT%H:%M:%SZ' > "$run_dir/completed-time.txt"
if [[ "${DC_TRAIN_AFTER_PILOT:-0}" == 1 ]]; then
  cleanup
  wait "$monitor_pid" 2>/dev/null || true
  export DC_VALIDATED_PILOT="$run_dir"
  export DC_RUN_ID="${DC_TRAIN_RUN_ID:-train-01}"
  export DC_LOCK_HELD=1
  exec bash scripts/compute/train.sh
fi
