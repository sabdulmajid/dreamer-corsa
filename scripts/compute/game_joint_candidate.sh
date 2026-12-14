#!/usr/bin/env bash
# Separate centerline-only joint candidate; preserve the native baseline.
set -euo pipefail
: "${DC_PROJECT_ROOT:?Set persistent project root}"
: "${DC_SOURCE_LEARNER:?Set the stopped native baseline learner}"
: "${DC_SOURCE_CHECKPOINT_SHA256:?Set its exact checkpoint digest}"
: "${DC_SOURCE_EVALUATION:?Set the saved baseline RISE evaluation}"
: "${DC_CENTERLINE_CLEAN:?Set the one-episode clean centerline dataset}"
: "${DC_CENTERLINE_RECOVERY:?Set the two-episode pulse centerline dataset}"
: "${DC_CLEAN_MANIFEST_SHA256:?Set the clean manifest digest}"
: "${DC_RECOVERY_MANIFEST_SHA256:?Set the recovery manifest digest}"
source "$DC_PROJECT_ROOT/source/scripts/compute/game_runtime.sh"
test ! -e "$run_dir/gpu-gate"
test ! -e "$run_dir/learner"
"$python" scripts/compute/learner_guard.py "$DC_SOURCE_LEARNER" "$run_dir/source-learner-hashes.json" \
  --checkpoint-sha256 "$DC_SOURCE_CHECKPOINT_SHA256"
check_datasets() {
  "$python" - <<'PYCODE'
import hashlib, json, os, pathlib
for prefix, count, recovery in [('CLEAN', 1, False), ('RECOVERY', 2, True)]:
    root = pathlib.Path(os.environ['DC_CENTERLINE_' + prefix])
    raw = (root / 'dataset.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != os.environ['DC_' + prefix + '_MANIFEST_SHA256']:
        raise RuntimeError('Centerline dataset manifest changed')
    data = json.loads(raw)
    if (data['status'] != 'complete' or len(data['episodes']) != count
            or data['schema_version'] != 2
            or not data['policy_source'].startswith('actual_game_privileged_centerline_reference')
            or not all(ep['valid_reference_lap'] and ep['track_id'] == 'rwanda_official_short'
                       and ep['track_split'] == 'train' for ep in data['episodes'])
            or not all((ep['bc_excluded_action_count'] > 0) == recovery for ep in data['episodes'])):
        raise RuntimeError('Expected one clean and two strict TRAIN centerline recovery laps')
PYCODE
}
check_datasets
run_python -m corsa_learning.audit_policy --checkpoint "$DC_SOURCE_LEARNER/ckpt" \
  --evaluation "$DC_SOURCE_EVALUATION" --platform cuda --comparison auto \
  --output "$run_dir/baseline-policy-replay-audit.json"
joint_args=(--source-run "$DC_SOURCE_LEARNER" --dataset "$DC_CENTERLINE_CLEAN"
  --dataset "$DC_CENTERLINE_RECOVERY" --platform cuda --batch-size 4 --sequence-length 64
  --world-learning-rate 1e-5 --actor-learning-rate 3e-4 --mirror-probability 0.5
  --brake-row-weight 3 --slow-turn-row-weight 2 --seed 1302 --max-demonstration-steps 25000)
# This small software/performance gate is retained separately. Its weights are
# not used by the 1000-update candidate, which starts from the unchanged source.
run_python -m corsa_learning.sequence_clone "${joint_args[@]}" --updates 10 --logdir "$run_dir/gpu-gate"
"$python" - "$run_dir" "$DC_SOURCE_LEARNER" <<'PYCODE'
import datetime, json, math, pathlib, sys, time
root, source = map(pathlib.Path, sys.argv[1:])
gate = json.load(open(root / 'gpu-gate/summary.json'))
before = json.load(open(source / 'run.json'))
rows = [json.loads(line) for line in (root / 'gpu-gate/sequence_metrics.jsonl').read_text().splitlines()]
if (gate['status'] != 'complete' or gate['joint_updates'] != 10 or gate['updates'] != 1003
        or gate['new_updates'] != 0 or gate['source_files_unchanged'] is not True
        or gate['replay_files_unchanged'] is not True
        or gate['behavior_cloning_updates'] != before.get('behavior_cloning_updates', 0) + 10
        or gate['joint_supervised_updates'] != before.get('joint_supervised_updates', 0) + 10
        or gate['frozen_parameters_sha256_before'] != gate['frozen_parameters_sha256_after']
        or not all(gate['parameter_groups_before'][key] != value
                   for key, value in gate['parameter_groups_after'].items())
        or not all(math.isfinite(value) for row in rows for value in row['metrics'].values())):
    raise RuntimeError('Joint size1m GPU gate failed')
seconds_per_update = (rows[-1]['wall_seconds'] - rows[-6]['wall_seconds']) / 5
start = datetime.datetime.fromisoformat((root / 'stage-started.txt').read_text().strip().replace('Z', '+00:00')).timestamp()
remaining = 45 * 60 - (time.time() - start)
# Full 9000-frame evaluation was measured at about 5.09 action frames/s.
# Reserve 1900 seconds for that upper horizon and prediction reports.
estimated_seconds = 2 * seconds_per_update * 1000 + 1900 + 60
record = {'status': 'passed' if estimated_seconds < remaining else 'insufficient_walltime',
    'gate_updates': 10, 'gate_weights_used_by_candidate': False,
    'steady_seconds_per_update': seconds_per_update,
    'estimated_candidate_and_maximum_evaluation_seconds': estimated_seconds,
    'remaining_allocation_seconds': remaining, 'automatic_continuation': False}
(root / 'gpu-gate-result.json').write_text(json.dumps(record, indent=2) + '\n')
if record['status'] != 'passed':
    raise RuntimeError('Measured joint rate does not fit this bounded allocation')
PYCODE
run_python -m corsa_learning.sequence_clone "${joint_args[@]}" --updates 1000 --logdir "$run_dir/learner"
"$python" - "$run_dir/learner" "$DC_SOURCE_LEARNER" <<'PYCODE'
import json, math, pathlib, sys
root, source = map(pathlib.Path, sys.argv[1:])
summary = json.load(open(root / 'summary.json'))
before = json.load(open(source / 'run.json'))
if (summary['status'] != 'complete' or summary['joint_updates'] != 1000
        or summary['updates'] != 1003 or summary['new_updates'] != 0
        or summary['source_files_unchanged'] is not True or summary['replay_files_unchanged'] is not True
        or summary['frozen_parameters_sha256_before'] != summary['frozen_parameters_sha256_after']
        or summary['behavior_cloning_updates'] != before.get('behavior_cloning_updates', 0) + 1000
        or summary['joint_supervised_updates'] != before.get('joint_supervised_updates', 0) + 1000
        or not all(math.isfinite(value) for field in ('fitting_metrics_before', 'fitting_metrics_after')
                   for value in summary[field].values())):
    raise RuntimeError('Joint candidate did not pass its numerical or preservation checks')
PYCODE
"$python" scripts/compute/learner_guard.py "$DC_SOURCE_LEARNER" "$run_dir/source-learner-hashes.json" \
  --checkpoint-sha256 "$DC_SOURCE_CHECKPOINT_SHA256" --verify
check_datasets
run_python -m corsa_learning.evaluate --backend game --tracks rwanda_official_short \
  --platform cuda --checkpoint "$run_dir/learner/ckpt" --logdir "$run_dir/train-evaluation" \
  --episodes 1 --seed 0 --max-episode-steps 9000 --initial-speed-mps 5 \
  --action-readout mean --predictions --prediction-start-steps 0,400,800,1200,1600,2000
run_python -m corsa_learning.audit_policy --checkpoint "$run_dir/learner/ckpt" \
  --evaluation "$run_dir/train-evaluation" --platform cuda --comparison exact \
  --output "$run_dir/policy-replay-audit.json"
"$python" - "$run_dir" <<'PYCODE'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
learner = json.load(open(root / 'learner/summary.json'))
evaluation = json.load(open(root / 'train-evaluation/evaluation.json'))
if (evaluation['checkpoint_sha256'] != learner['checkpoint_sha256']
        or evaluation['training_updates'] != 1003
        or evaluation['behavior_cloning_updates'] != learner['behavior_cloning_updates']
        or evaluation['episodes'] != 1 or evaluation['teacher_enabled'] is not False
        or evaluation['training_writes'] is not False):
    raise RuntimeError('Native joint evaluation does not match the frozen candidate')
(root / 'summary.json').write_text(json.dumps({'kind': 'native_centerline_joint_candidate',
    'status': 'complete', 'native_updates': 1003, 'new_native_updates': 0,
    'behavior_cloning_updates': learner['behavior_cloning_updates'],
    'joint_supervised_updates': learner['joint_supervised_updates'],
    'checkpoint_sha256': learner['checkpoint_sha256'], 'train_laps': evaluation['lap_successes'],
    'evaluation_attempts': 1, 'test_venue_exposed': False, 'automatic_continuation': False}, indent=2) + '\n')
PYCODE
check_datasets
date -u +'%Y-%m-%dT%H:%M:%SZ' > "$run_dir/completed-time.txt"
