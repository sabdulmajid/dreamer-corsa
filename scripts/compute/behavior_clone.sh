#!/usr/bin/env bash
# Train only actor weights on frozen Dreamer features; preserve the source run.
set -euo pipefail
: "${SLURM_JOB_ID:?Run inside a scheduler allocation}"
: "${DC_PROJECT_ROOT:?Set persistent project directory}"
: "${DC_RUN_ID:?Set a new run identifier}"
: "${DC_SOURCE_LEARNER:?Set the stopped source learner directory}"
: "${DC_SOURCE_CHECKPOINT_SHA256:?Set the exact source checkpoint digest}"
: "${DC_BC_UPDATES:?Set the bounded behavior-cloning update count}"
: "${DC_NATIVE_UPDATES:?Set the source native update count}"
source_dir="$DC_PROJECT_ROOT/source"
env_dir="$DC_PROJECT_ROOT/env"
run_dir="$DC_PROJECT_ROOT/runs/$DC_RUN_ID"
prior_bc_updates="${DC_PRIOR_BC_UPDATES:-0}"
if [[ "${DC_COLLECT_RECOVERY:-0}" == 1 ]]; then
  export DC_DEMONSTRATIONS="$run_dir/demonstrations"
  test ! -e "$DC_DEMONSTRATIONS"
else
  : "${DC_DEMONSTRATIONS:?Set the completed TRAIN dataset directory}"
  : "${DC_DATASET_MANIFEST_SHA256:?Set the verified dataset manifest digest}"
fi
mkdir -p "$run_dir"
exec 9>"$DC_PROJECT_ROOT/.pilot.lock"
flock -n 9 || { echo 'Another project GPU job holds the lock.' >&2; exit 73; }
exec > >(tee -a "$run_dir/stage.log") 2>&1
test ! -e "$run_dir/learner"
test ! -e "$run_dir/baseline-mean-train-evaluation"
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
"$python" - "$DC_SOURCE_LEARNER/run.json" "$prior_bc_updates" <<'PYCODE'
import json, sys
if json.load(open(sys.argv[1])).get('behavior_cloning_updates', 0) != int(sys.argv[2]):
    raise RuntimeError('Source behavior-cloning count differs from the reviewed stage')
PYCODE
if [[ "${DC_COLLECT_RECOVERY:-0}" == 1 ]]; then
  "$python" -m corsa_learning.collect --logdir "$DC_DEMONSTRATIONS" \
    --tracks oval_train_001 --episodes 10 --seed 1000 --steering-perturbation 0.25 \
    --perturbation-steps 12 --perturbation-interval 125 --perturbation-warmup 25 \
    --max-wall-seconds 480
  "$python" - "$DC_DEMONSTRATIONS/dataset.json" <<'PYCODE'
import json, sys
manifest = json.load(open(sys.argv[1]))
if (manifest['status'] != 'complete' or len(manifest['episodes']) != 10
        or manifest['valid_reference_laps'] < 5
        or manifest['policy_source'] != 'privileged_reference_controller_with_perturbations'):
    raise RuntimeError('Recovery collection did not pass the ten-attempt and five-lap gate')
profile = manifest['collection']['steering_perturbation']
if not profile['enabled'] or any(profile[key] != expected for key, expected in
        [('amplitude', .25), ('steps', 12), ('interval', 125), ('warmup', 25)]):
    raise RuntimeError('Recovery collection settings differ from the reviewed stage')
for episode in manifest['episodes']:
    mask = episode.get('bc_excluded_action_indices', [])
    if (not mask or len(mask) != episode.get('bc_excluded_action_count')
            or len(mask) != len(set(mask))
            or any(type(index) is not int or not 0 <= index < episode['steps'] for index in mask)):
        raise RuntimeError('Recovery collection lacks a valid declared supervision mask')
print(json.dumps({'recovery_collection_gate': 'passed', 'learned_driver': False,
    'valid_reference_laps': manifest['valid_reference_laps'],
    'excluded_forced_action_rows': sum(ep['bc_excluded_action_count'] for ep in manifest['episodes'])}))
PYCODE
  export DC_DATASET_MANIFEST_SHA256="$("$python" -c 'import hashlib, pathlib, sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' "$DC_DEMONSTRATIONS/dataset.json")"
fi
check_dataset() {
  "$python" - "$DC_DEMONSTRATIONS/dataset.json" "$DC_DATASET_MANIFEST_SHA256" <<'PYCODE'
import hashlib, pathlib, sys
if hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest() != sys.argv[2]:
    raise RuntimeError('Dataset manifest differs from the reviewed data')
PYCODE
}
evaluate_pair() {
  local checkpoint="$1" label="$2" readout="$3"
  for split in train validation; do
    if [[ "$split" == train ]]; then track=oval_train_001; else track=oval_validation_101; fi
    "$python" -m corsa_learning.evaluate --backend sim --platform cuda \
      --checkpoint "$checkpoint" --logdir "$run_dir/$label-$split-evaluation" \
      --tracks "$track" --episodes 3 --max-episode-steps 3000 \
      --action-readout "$readout" --predictions --prediction-start-steps 0,200,400,600
  done
}
check_dataset
if [[ "${DC_SKIP_BASELINE:-0}" != 1 ]]; then
  evaluate_pair "$DC_SOURCE_LEARNER/ckpt" baseline-mean mean
fi
"$python" scripts/compute/learner_guard.py "$DC_SOURCE_LEARNER" "$run_dir/source-learner-hashes.json" \
  --checkpoint-sha256 "$DC_SOURCE_CHECKPOINT_SHA256" --verify
"$python" -m corsa_learning.behavior_clone --source-run "$DC_SOURCE_LEARNER" \
  --dataset "$DC_DEMONSTRATIONS" --logdir "$run_dir/learner" --platform cuda \
  --updates "$DC_BC_UPDATES" --batch-size 256 --learning-rate 0.0003 \
  --max-demonstration-steps 20000
"$python" - "$run_dir/learner" "$DC_NATIVE_UPDATES" "$DC_BC_UPDATES" "$prior_bc_updates" <<'PYCODE'
import json, math, pathlib, sys
root = pathlib.Path(sys.argv[1])
summary = json.loads((root / 'summary.json').read_text())
run = json.loads((root / 'run.json').read_text())
if (summary['status'] != 'complete' or summary['updates'] != int(sys.argv[2])
        or summary['new_updates'] != 0 or summary['bc_updates'] != int(sys.argv[3])
        or run['behavior_cloning_updates'] != int(sys.argv[3]) + int(sys.argv[4])):
    raise RuntimeError('Unexpected native or behavior-cloning update count')
if summary['frozen_parameters_sha256_before'] != summary['frozen_parameters_sha256_after']:
    raise RuntimeError('Behavior cloning changed frozen model state')
if summary['actor_sha256_before'] == summary['actor_sha256_after']:
    raise RuntimeError('Behavior cloning did not change actor parameters')
for metrics in (summary['fitting_metrics_before'], summary['fitting_metrics_after']):
    if not all(math.isfinite(value) for value in metrics.values()):
        raise RuntimeError('Behavior-cloning fitting metrics are non-finite')
print(json.dumps({'actor_only_gate': 'passed', 'native_updates': summary['updates'],
    'behavior_cloning_updates': run['behavior_cloning_updates'], 'frozen_state_unchanged': True}))
PYCODE
"$python" scripts/compute/learner_guard.py "$DC_SOURCE_LEARNER" "$run_dir/source-learner-hashes.json" \
  --checkpoint-sha256 "$DC_SOURCE_CHECKPOINT_SHA256" --verify
for readout in sample mean; do
  evaluate_pair "$run_dir/learner/ckpt" "bc-$readout" "$readout"
done
check_dataset
"$python" scripts/compute/learner_guard.py "$DC_SOURCE_LEARNER" "$run_dir/source-learner-hashes.json" \
  --checkpoint-sha256 "$DC_SOURCE_CHECKPOINT_SHA256" --verify
date -u +'%Y-%m-%dT%H:%M:%SZ' > "$run_dir/completed-time.txt"
