#!/usr/bin/env bash
# Evaluate one frozen checkpoint on the untouched test track; perform no training.
set -euo pipefail
: "${SLURM_JOB_ID:?Run inside a scheduler allocation}"
: "${DC_PROJECT_ROOT:?Set persistent project directory}"
: "${DC_RUN_ID:?Set a new run identifier}"
: "${DC_SOURCE_LEARNER:?Set the stopped source learner directory}"
: "${DC_SOURCE_CHECKPOINT_SHA256:?Set the exact source checkpoint digest}"
source_dir="$DC_PROJECT_ROOT/source"
env_dir="$DC_PROJECT_ROOT/env"
run_dir="$DC_PROJECT_ROOT/runs/$DC_RUN_ID"
mkdir -p "$run_dir"
exec 9>"$DC_PROJECT_ROOT/.pilot.lock"
flock -n 9 || { echo 'Another project GPU job holds the lock.' >&2; exit 73; }
exec > >(tee -a "$run_dir/stage.log") 2>&1
test ! -e "$run_dir/mean-test-evaluation"
test ! -e "$run_dir/sample-test-evaluation"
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
"$python" - "$run_dir/evaluation-protocol.json" "$DC_SOURCE_CHECKPOINT_SHA256" <<'PYCODE'
import hashlib, json, pathlib, sys
manifest = pathlib.Path('assets/tracks/rect_test_1001/manifest.json')
track = json.loads(manifest.read_text())
if track['track_id'] != 'rect_test_1001' or track['split'] != 'test':
    raise RuntimeError('Expected the fixed held-out rectangle track')
protocol = {'primary_readout': 'mean', 'secondary_readout': 'sample',
    'selection_source': 'Earlier train/validation evaluations; selected before test outcomes',
    'track_id': track['track_id'], 'track_split': track['split'],
    'track_manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
    'checkpoint_sha256': sys.argv[2], 'native_updates': 4089,
    'behavior_cloning_updates': 2000, 'episodes_per_readout': 3,
    'environment_seeds': [0, 100000, 200000], 'policy_seed': 0,
    'policy_action_counter_starts': [0, 1000000, 2000000],
    'max_episode_steps': 3000, 'initial_speed_mps': 5.0, 'policy_hz': 25,
    'prediction_start_steps': [0, 200, 400, 600, 1000],
    'training_enabled': False, 'tuning_enabled': False,
    'retry_policy': 'One attempt per planned episode; no outcome-selected retries'}
pathlib.Path(sys.argv[1]).write_text(json.dumps(protocol, indent=2) + '\n')
PYCODE
for readout in mean sample; do
  "$python" -m corsa_learning.evaluate --backend sim --platform cuda \
    --checkpoint "$DC_SOURCE_LEARNER/ckpt" --logdir "$run_dir/$readout-test-evaluation" \
    --tracks rect_test_1001 --episodes 3 --seed 0 --max-episode-steps 3000 --initial-speed-mps 5 \
    --action-readout "$readout" --predictions --prediction-start-steps 0,200,400,600,1000
  "$python" scripts/compute/learner_guard.py "$DC_SOURCE_LEARNER" "$run_dir/source-learner-hashes.json" \
    --checkpoint-sha256 "$DC_SOURCE_CHECKPOINT_SHA256" --verify
done
"$python" - "$run_dir" "$DC_SOURCE_CHECKPOINT_SHA256" <<'PYCODE'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
for readout in ('mean', 'sample'):
    result = json.loads((root / f'{readout}-test-evaluation/evaluation.json').read_text())
    if (result['episodes'] != 3 or result['checkpoint_sha256'] != sys.argv[2]
            or result['training_updates'] != 4089 or result['behavior_cloning_updates'] != 2000
            or result['action_readout'] != readout or result['teacher_enabled'] is not False
            or result['training_writes'] is not False or result['random_start'] is not False):
        raise RuntimeError('Evaluation differs from the fixed test protocol')
    for index, episode in enumerate(result['evaluation']):
        if (episode['track_id'] != 'rect_test_1001' or episode['final_info']['track_split'] != 'test'
                or episode['environment_seed'] != index * 100000 or episode['policy_seed'] != 0
                or episode['policy_action_counter_start'] != index * 1000000
                or episode['fixed_start'] is not True or episode['steps'] > 3000):
            raise RuntimeError('Episode differs from the fixed test protocol')
print(json.dumps({'test_protocol_verified': True, 'attempts_preserved': 6,
    'checkpoint_sha256': sys.argv[2], 'training_enabled': False}))
PYCODE
date -u +'%Y-%m-%dT%H:%M:%SZ' > "$run_dir/completed-time.txt"
