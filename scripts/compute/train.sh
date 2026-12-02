#!/usr/bin/env bash
# Bounded real simulator training after the GPU pilot has passed.
set -euo pipefail
: "${SLURM_JOB_ID:?Run inside a GPU allocation}"
: "${DC_PROJECT_ROOT:?Set persistent project directory}"
: "${DC_RUN_ID:?Set unique run identifier}"
: "${DC_VALIDATED_PILOT:?Set the path of a completed GPU pilot}"
source_dir="$DC_PROJECT_ROOT/source"
env_dir="$DC_PROJECT_ROOT/env"
run_dir="$DC_PROJECT_ROOT/runs/$DC_RUN_ID"
learner_dir="${DC_LEARNER_DIR:-$run_dir/learner}"
mkdir -p "$run_dir"
if [[ "${DC_LOCK_HELD:-0}" != 1 ]]; then
  exec 9>"$DC_PROJECT_ROOT/.pilot.lock"
  flock -n 9 || { echo 'Another project GPU job holds the lock.' >&2; exit 73; }
fi
exec > >(tee -a "$run_dir/train.log") 2>&1
test -f "$DC_VALIDATED_PILOT/completed-time.txt"
export XDG_CACHE_HOME="$DC_PROJECT_ROOT/cache"
export PLAYWRIGHT_BROWSERS_PATH="$env_dir/browsers"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$DC_PROJECT_ROOT/cache/jax"
export JAX_COMPILATION_CACHE_MAX_SIZE=4294967296
mkdir -p "$JAX_COMPILATION_CACHE_DIR"
chmod 700 "$JAX_COMPILATION_CACHE_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export LD_LIBRARY_PATH="$env_dir/browser-libs/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export DC_SOURCE_STATE_FILE="$DC_PROJECT_ROOT/source-state.json"
test -f "$DC_SOURCE_STATE_FILE"
cp "$DC_SOURCE_STATE_FILE" "$run_dir/source-state.json"
cd "$source_dir"
node_bin="$source_dir/node_modules/node/bin/node"
export CORSA_CHROME_PATH="$("$node_bin" -e 'import("playwright-core").then(({chromium})=>console.log(chromium.executablePath()))')"
"$node_bin" scripts/compute/webgl_smoke.mjs --out "$run_dir/webgl.json"
export CORSA_CHROME_ARGS="$("$node_bin" --input-type=module -e 'import fs from "node:fs"; const d=JSON.parse(fs.readFileSync(process.argv[1],"utf8")); if(!d.accepted) process.exit(1); console.log(JSON.stringify(d.attempts.find(a=>a.hardware).args));' "$run_dir/webgl.json")"
date -u +'%Y-%m-%dT%H:%M:%SZ' > "$run_dir/start-time.txt"
printf '%s\n' "$SLURM_JOB_ID" > "$run_dir/job-id.txt"
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv > "$run_dir/gpu.csv"
nvidia-smi --query-gpu=timestamp,uuid,memory.used,utilization.gpu --format=csv -l 2 > "$run_dir/gpu-samples.csv" &
monitor_pid=$!
cleanup() { kill "$monitor_pid" 2>/dev/null || true; }
trap cleanup EXIT
"$node_bin" packages/sensor-renderer/build.mjs
resume_args=()
if [[ "${DC_RESUME:-0}" == 1 ]]; then
  test -f "$learner_dir/summary.json"
  test -d "$learner_dir/ckpt"
  cp "$learner_dir/summary.json" "$run_dir/prior-training-summary.json"
  cp -a "$learner_dir/ckpt" "$run_dir/resume-input-checkpoint"
  resume_args+=(--resume)
fi
PYTHONPATH=python "$env_dir/venv/bin/python" -m corsa_learning.train \
  --backend sim --model "${DC_MODEL:-size1m}" --platform cuda \
  --batch-size "${DC_BATCH_SIZE:-8}" --batch-length "${DC_BATCH_LENGTH:-64}" \
  --train-ratio "${DC_TRAIN_RATIO:-32}" --random-start \
  --steps "${DC_STEPS:-10000}" --tracks "${DC_TRACKS:-oval_train_001}" \
  --seed "${DC_SEED:-0}" --save-every 180 --logdir "$learner_dir" "${resume_args[@]}"
cp "$learner_dir/summary.json" "$run_dir/training-summary.json"
if [[ "${DC_RESUME:-0}" != 1 ]]; then
  PYTHONPATH=python "$env_dir/venv/bin/python" -m corsa_learning.evaluate \
    --backend sim --platform cuda --checkpoint "$learner_dir/initial-ckpt" \
    --logdir "$run_dir/baseline-evaluation" --tracks "${DC_TRACKS:-oval_train_001}" \
    --episodes 3 --max-episode-steps 3000
fi
PYTHONPATH=python "$env_dir/venv/bin/python" -m corsa_learning.evaluate \
  --backend sim --platform cuda --checkpoint "$learner_dir/ckpt" \
  --logdir "$run_dir/evaluation" --tracks "${DC_TRACKS:-oval_train_001}" \
  --episodes 3 --max-episode-steps 3000 --predictions
if [[ -n "${DC_VALIDATION_TRACKS:-}" ]]; then
  PYTHONPATH=python "$env_dir/venv/bin/python" -m corsa_learning.evaluate \
    --backend sim --platform cuda --checkpoint "$learner_dir/ckpt" \
    --logdir "$run_dir/validation-evaluation" --tracks "$DC_VALIDATION_TRACKS" \
    --episodes 3 --max-episode-steps 3000 --predictions
fi
"$env_dir/venv/bin/python" - "$learner_dir/ckpt" "$run_dir/checkpoint-sha256.json" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
files = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
         for p in sorted(root.rglob('*')) if p.is_file()}
pathlib.Path(sys.argv[2]).write_text(json.dumps(files, indent=2) + '\n')
PY
date -u +'%Y-%m-%dT%H:%M:%SZ' > "$run_dir/completed-time.txt"
