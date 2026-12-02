#!/usr/bin/env bash
# Separate, labelled demonstration data and ordinary Dreamer replay updates.
set -euo pipefail
: "${SLURM_JOB_ID:?Run inside a scheduler allocation}"
: "${DC_PROJECT_ROOT:?Set persistent project directory}"
: "${DC_RUN_ID:?Set a new run identifier}"
: "${DC_SOURCE_LEARNER:?Set the stopped source learner directory}"
: "${DC_SOURCE_CHECKPOINT_SHA256:?Set the exact source checkpoint digest}"
: "${DC_DEMO_UPDATES:?Set the bounded offline update count}"
source_dir="$DC_PROJECT_ROOT/source"
env_dir="$DC_PROJECT_ROOT/env"
run_dir="$DC_PROJECT_ROOT/runs/$DC_RUN_ID"
mkdir -p "$run_dir"
exec 9>"$DC_PROJECT_ROOT/.pilot.lock"
flock -n 9 || { echo 'Another project GPU job holds the lock.' >&2; exit 73; }
exec > >(tee -a "$run_dir/stage.log") 2>&1
test ! -e "$run_dir/learner"
test ! -e "$run_dir/demonstrations"
export XDG_CACHE_HOME="$DC_PROJECT_ROOT/cache"
export PLAYWRIGHT_BROWSERS_PATH="$env_dir/browsers"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.18
export JAX_COMPILATION_CACHE_DIR="$DC_PROJECT_ROOT/cache/jax"
export JAX_COMPILATION_CACHE_MAX_SIZE=4294967296
mkdir -p "$JAX_COMPILATION_CACHE_DIR"
chmod 700 "$JAX_COMPILATION_CACHE_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export LD_LIBRARY_PATH="$env_dir/browser-libs/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export DC_SOURCE_STATE_FILE="$DC_PROJECT_ROOT/source-state.json"
export PYTHONPATH="$source_dir/python"
test -f "$DC_SOURCE_STATE_FILE"
cp "$DC_SOURCE_STATE_FILE" "$run_dir/source-state.json"
cd "$source_dir"
python="$env_dir/venv/bin/python"
node_bin="$source_dir/node_modules/node/bin/node"
date -u +'%Y-%m-%dT%H:%M:%SZ' > "$run_dir/start-time.txt"
printf '%s\n' "$SLURM_JOB_ID" > "$run_dir/job-id.txt"
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv > "$run_dir/gpu.csv"
nvidia-smi --query-gpu=timestamp,uuid,memory.used,utilization.gpu --format=csv -l 2 > "$run_dir/gpu-samples.csv" &
monitor_pid=$!
cleanup() { kill "$monitor_pid" 2>/dev/null || true; }
trap cleanup EXIT
"$python" scripts/compute/learner_guard.py "$DC_SOURCE_LEARNER" "$run_dir/source-learner-hashes.json" \
  --checkpoint-sha256 "$DC_SOURCE_CHECKPOINT_SHA256"
export CORSA_CHROME_PATH="$("$node_bin" -e 'import("playwright-core").then(({chromium})=>console.log(chromium.executablePath()))')"
"$node_bin" scripts/compute/webgl_smoke.mjs --out "$run_dir/webgl.json"
export CORSA_CHROME_ARGS="$("$node_bin" --input-type=module -e 'import fs from "node:fs"; const d=JSON.parse(fs.readFileSync(process.argv[1],"utf8")); if(!d.accepted) process.exit(1); console.log(JSON.stringify(d.attempts.find(a=>a.hardware).args));' "$run_dir/webgl.json")"
"$node_bin" packages/sensor-renderer/build.mjs
"$python" -m corsa_learning.collect --logdir "$run_dir/demonstrations" \
  --tracks oval_train_001 --episodes 10 --seed 1000 --max-wall-seconds 480
"$python" - "$run_dir/demonstrations/dataset.json" <<'PY'
import json, sys
dataset = json.load(open(sys.argv[1]))
if dataset['status'] != 'complete' or len(dataset['episodes']) != 10:
    raise RuntimeError('Collection must finish all ten labelled attempts before replay import')
if dataset['valid_reference_laps'] < 5:
    raise RuntimeError('Fewer than five strict TRAIN reference laps; retain data and review collection')
print(json.dumps({'collection_gate': 'passed', 'valid_reference_laps': dataset['valid_reference_laps'],
                  'learned_driver': False, 'policy_source': dataset['policy_source']}))
PY
"$python" -m corsa_learning.offline --source-run "$DC_SOURCE_LEARNER" \
  --dataset "$run_dir/demonstrations" --logdir "$run_dir/learner" --platform cuda \
  --updates "$DC_DEMO_UPDATES" --max-demonstration-steps 20000 --save-every 180
"$python" scripts/compute/learner_guard.py "$DC_SOURCE_LEARNER" "$run_dir/source-learner-hashes.json" \
  --checkpoint-sha256 "$DC_SOURCE_CHECKPOINT_SHA256" --verify
for split in train validation; do
  if [[ "$split" == train ]]; then track=oval_train_001; else track=oval_validation_101; fi
  "$python" -m corsa_learning.evaluate --backend sim --platform cuda \
    --checkpoint "$run_dir/learner/ckpt" --logdir "$run_dir/$split-evaluation" \
    --tracks "$track" --episodes 3 --max-episode-steps 3000 \
    --predictions --prediction-start-steps 0,200,400,600
done
"$python" scripts/compute/learner_guard.py "$DC_SOURCE_LEARNER" "$run_dir/source-learner-hashes.json" \
  --checkpoint-sha256 "$DC_SOURCE_CHECKPOINT_SHA256" --verify
date -u +'%Y-%m-%dT%H:%M:%SZ' > "$run_dir/completed-time.txt"
