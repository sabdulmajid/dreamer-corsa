#!/usr/bin/env bash
# One fixed RISE attempt from an existing checkpoint, with no learner writes.
set -euo pipefail
: "${DC_PROJECT_ROOT:?Set persistent project root}"
: "${DC_SOURCE_LEARNER:?Set the stopped evaluation-compatible learner}"
: "${DC_SOURCE_CHECKPOINT_SHA256:?Set the frozen checkpoint digest}"
source "$DC_PROJECT_ROOT/source/scripts/compute/game_runtime.sh"
"$python" scripts/compute/learner_guard.py "$DC_SOURCE_LEARNER" "$run_dir/source-learner-hashes.json" \
  --checkpoint-sha256 "$DC_SOURCE_CHECKPOINT_SHA256"
"$python" - "$run_dir" <<'PYCODE'
import json, os, pathlib, sys
protocol = {'kind': 'frozen_checkpoint_RISE_device_replication', 'status': 'frozen_before_evaluation',
    'checkpoint_sha256': os.environ['DC_SOURCE_CHECKPOINT_SHA256'], 'track_id': 'rwanda_official_short',
    'episodes': 1, 'policy_seed': 1, 'action_readout': 'mean', 'initial_speed_mps': 5,
    'max_episode_steps': 9000, 'policy_hz': 25, 'training_enabled': False,
    'teacher_enabled': False, 'test_venue_exposed': False,
    'prediction_start_steps': [0, 400, 800, 1200, 1600, 2000], 'success_selected_retry': False}
(pathlib.Path(sys.argv[1]) / 'evaluation-protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
PYCODE
run_python -m corsa_learning.evaluate --backend game --tracks rwanda_official_short \
  --platform cuda --checkpoint "$DC_SOURCE_LEARNER/ckpt" --logdir "$run_dir/train-evaluation" \
  --episodes 1 --seed 1 --max-episode-steps 9000 --initial-speed-mps 5 \
  --action-readout mean --predictions --prediction-start-steps 0,400,800,1200,1600,2000
run_python -m corsa_learning.audit_policy --checkpoint "$DC_SOURCE_LEARNER/ckpt" \
  --evaluation "$run_dir/train-evaluation" --platform cuda --comparison exact \
  --output "$run_dir/policy-replay-audit.json"
"$python" scripts/compute/learner_guard.py "$DC_SOURCE_LEARNER" "$run_dir/source-learner-hashes.json" \
  --checkpoint-sha256 "$DC_SOURCE_CHECKPOINT_SHA256" --verify
"$python" - "$run_dir" <<'PYCODE'
import json, os, pathlib, sys
root = pathlib.Path(sys.argv[1])
evaluation = json.load(open(root / 'train-evaluation/evaluation.json'))
audit = json.load(open(root / 'policy-replay-audit.json'))
if (evaluation['checkpoint_sha256'] != os.environ['DC_SOURCE_CHECKPOINT_SHA256']
        or evaluation['episodes'] != 1 or evaluation['teacher_enabled'] is not False
        or evaluation['training_writes'] is not False or audit['exact_reproduction_passed'] is not True):
    raise RuntimeError('Frozen native evaluation or exact actor replay failed')
(root / 'summary.json').write_text(json.dumps({'kind': 'native_frozen_checkpoint_evaluation',
    'status': 'complete', 'checkpoint_sha256': evaluation['checkpoint_sha256'],
    'native_updates': evaluation['training_updates'],
    'behavior_cloning_updates': evaluation['behavior_cloning_updates'],
    'train_laps': evaluation['lap_successes'], 'evaluation_attempts': 1,
    'exact_policy_replay_passed': True, 'training_enabled': False,
    'test_venue_exposed': False, 'automatic_continuation': False}, indent=2) + '\n')
PYCODE
date -u +'%Y-%m-%dT%H:%M:%SZ' > "$run_dir/completed-time.txt"
