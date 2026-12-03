#!/usr/bin/env bash
# One labelled native Dreamer + BC candidate, followed by a full TRAIN attempt.
set -euo pipefail
: "${DC_PROJECT_ROOT:?Set persistent project root}"
: "${DC_SOURCE_LEARNER:?Set the stopped fresh size1m bootstrap directory}"
: "${DC_SOURCE_CHECKPOINT_SHA256:?Set the exact fresh bootstrap checkpoint digest}"
: "${DC_DEMONSTRATIONS:?Set the validated two-lap native TRAIN dataset}"
: "${DC_DATASET_MANIFEST_SHA256:?Set its exact manifest digest}"
source "$DC_PROJECT_ROOT/source/scripts/compute/game_runtime.sh"
test ! -e "$run_dir/worldmodel"
test ! -e "$run_dir/learner"
"$python" scripts/compute/learner_guard.py "$DC_SOURCE_LEARNER" "$run_dir/source-learner-hashes.json" \
  --checkpoint-sha256 "$DC_SOURCE_CHECKPOINT_SHA256"
check_dataset() {
  "$python" - "$DC_DEMONSTRATIONS/dataset.json" "$DC_DATASET_MANIFEST_SHA256" <<'PYCODE'
import hashlib, pathlib, sys
if hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest() != sys.argv[2]:
    raise RuntimeError('Native dataset manifest changed after validation')
PYCODE
}
check_dataset
"$python" - "$DC_SOURCE_LEARNER" <<'PYCODE'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
run, summary = [json.load(open(root / name)) for name in ('run.json', 'summary.json')]
if (run['backend'] != 'game' or run['model'] != 'size1m' or summary['updates'] != 3
        or run.get('behavior_cloning_updates', 0) != 0 or run.get('demonstration_assisted', False)):
    raise RuntimeError('First native candidate must start from the fresh three-update size1m bootstrap')
PYCODE
run_python -m corsa_learning.offline --source-run "$DC_SOURCE_LEARNER" \
  --dataset "$DC_DEMONSTRATIONS" --logdir "$run_dir/worldmodel" --platform cuda \
  --updates 1000 --max-demonstration-steps 20000
run_python -m corsa_learning.behavior_clone --source-run "$run_dir/worldmodel" \
  --dataset "$DC_DEMONSTRATIONS" --logdir "$run_dir/learner" --platform cuda \
  --updates 1000 --batch-size 256 --learning-rate 0.0003 --max-demonstration-steps 20000
"$python" - "$run_dir" <<'PYCODE'
import json, math, pathlib, sys
root = pathlib.Path(sys.argv[1])
world = json.load(open(root / 'worldmodel/summary.json'))
bc = json.load(open(root / 'learner/summary.json'))
run = json.load(open(root / 'learner/run.json'))
if (world['status'] != 'complete' or world['updates'] != 1003 or world['new_updates'] != 1000
        or world['final_metrics_update'] != 1003 or bc['status'] != 'complete'
        or bc['updates'] != 1003 or bc['new_updates'] != 0 or bc['bc_updates'] != 1000
        or run['behavior_cloning_updates'] != 1000
        or bc['frozen_parameters_sha256_before'] != bc['frozen_parameters_sha256_after']
        or bc['actor_sha256_before'] == bc['actor_sha256_after']):
    raise RuntimeError('Native candidate update counts or frozen-state checks failed')
for values in (world['last_metrics'], bc['fitting_metrics_before'], bc['fitting_metrics_after']):
    if not all(math.isfinite(value) for value in values.values()):
        raise RuntimeError('Candidate training has non-finite metrics')
print(json.dumps({'native_training_gate': 'passed', 'native_updates': 1003,
    'behavior_cloning_updates': 1000, 'checkpoint_sha256': bc['checkpoint_sha256']}))
PYCODE
"$python" scripts/compute/learner_guard.py "$DC_SOURCE_LEARNER" "$run_dir/source-learner-hashes.json" \
  --checkpoint-sha256 "$DC_SOURCE_CHECKPOINT_SHA256" --verify
check_dataset
run_python -m corsa_learning.evaluate --backend game --tracks rwanda_official_short \
  --platform cuda --checkpoint "$run_dir/learner/ckpt" --logdir "$run_dir/train-evaluation" \
  --episodes 1 --seed 0 --max-episode-steps 9000 --initial-speed-mps 5 \
  --action-readout mean --predictions --prediction-start-steps 0,400,800,1200,1600,2000
"$python" - "$run_dir" <<'PYCODE'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
bc = json.load(open(root / 'learner/summary.json'))
evaluation = json.load(open(root / 'train-evaluation/evaluation.json'))
if (evaluation['checkpoint_sha256'] != bc['checkpoint_sha256']
        or evaluation['training_updates'] != 1003 or evaluation['behavior_cloning_updates'] != 1000
        or evaluation['episodes'] != 1 or evaluation['teacher_enabled'] is not False
        or evaluation['training_writes'] is not False):
    raise RuntimeError('Native learned evaluation did not match the candidate checkpoint')
(root / 'summary.json').write_text(json.dumps({'kind': 'native_dreamer_bc_candidate',
    'status': 'complete', 'native_updates': 1003, 'behavior_cloning_updates': 1000,
    'checkpoint_sha256': evaluation['checkpoint_sha256'], 'train_laps': evaluation['lap_successes'],
    'evaluation_attempts': 1, 'test_venue_exposed': False, 'automatic_continuation': False}, indent=2) + '\n')
PYCODE
check_dataset
date -u +'%Y-%m-%dT%H:%M:%SZ' > "$run_dir/completed-time.txt"
