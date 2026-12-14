#!/usr/bin/env bash
# Validate every recorded row on Linux before fitting; no renderer or GPU.
set -euo pipefail
: "${SLURM_JOB_ID:?Run through the scheduler}"
: "${DC_PROJECT_ROOT:?Set persistent project root}"
: "${DC_RUN_ID:?Set a new validation run ID}"
: "${DC_CENTERLINE_CLEAN:?Set the clean centerline dataset}"
: "${DC_CENTERLINE_RECOVERY:?Set the recovery centerline dataset}"
: "${DC_CLEAN_MANIFEST_SHA256:?Set the clean manifest digest}"
: "${DC_RECOVERY_MANIFEST_SHA256:?Set the recovery manifest digest}"
run_dir="$DC_PROJECT_ROOT/runs/$DC_RUN_ID"
mkdir -p "$run_dir"
test ! -e "$run_dir/summary.json"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu
export PYTHONPATH="$DC_PROJECT_ROOT/source/python"
export DC_SOURCE_STATE_FILE="$DC_PROJECT_ROOT/source-state.json"
cp "$DC_SOURCE_STATE_FILE" "$run_dir/source-state.json"
"$DC_PROJECT_ROOT/env/venv/bin/python" - "$run_dir" <<'PYCODE'
import hashlib, json, os, pathlib, sys, time
from corsa_env.game import GameEnv
from corsa_learning.demonstrations import dataset_episodes
started = time.monotonic()
results = []
for prefix, expected_count in [('CLEAN', 1), ('RECOVERY', 2)]:
    root = pathlib.Path(os.environ['DC_CENTERLINE_' + prefix])
    digest = hashlib.sha256((root / 'dataset.json').read_bytes()).hexdigest()
    if digest != os.environ['DC_' + prefix + '_MANIFEST_SHA256']:
        raise RuntimeError('Manifest identity changed before Linux validation')
    episodes = [{'steps': metadata['steps'], 'strict_valid_lap': metadata['valid_reference_lap'],
                 'forced_rows': metadata['bc_excluded_action_count']}
                for metadata, arrays in dataset_episodes(root, GameEnv().obs_space)]
    if len(episodes) != expected_count or not all(row['strict_valid_lap'] for row in episodes):
        raise RuntimeError('The required complete centerline laps did not validate')
    results.append({'dataset_kind': prefix.lower(), 'manifest_sha256': digest, 'episodes': episodes})
summary = {'kind': 'complete_native_centerline_Linux_validation', 'status': 'passed',
    'datasets': results, 'wall_seconds': time.monotonic() - started,
    'training_enabled': False, 'simulation_actions': 0, 'gpu_requested': False,
    'recorded_actions_and_masks_exact': True, 'dataset_bytes_changed': False}
(pathlib.Path(sys.argv[1]) / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary), flush=True)
PYCODE
