#!/usr/bin/env bash
# Collect two native TRAIN laps, then create a fresh size1m learner.
set -euo pipefail
: "${DC_PROJECT_ROOT:?Set persistent project root}"
source "$DC_PROJECT_ROOT/source/scripts/compute/game_runtime.sh"
test ! -e "$run_dir/demonstrations"
test ! -e "$run_dir/bootstrap"
run_python -m corsa_learning.collect_game --logdir "$run_dir/demonstrations" \
  --game-url "$CORSA_GAME_URL" --episodes 2 --seed 1000 \
  --max-episode-steps 9000 --max-wall-seconds 1200
"$python" - "$run_dir/demonstrations" <<'PYCODE'
import json, pathlib, sys
from corsa_env.game import GameEnv
from corsa_learning.demonstrations import dataset_episodes
root = pathlib.Path(sys.argv[1])
data = json.load(open(root / 'dataset.json'))
if (data['status'] != 'complete' or len(data['episodes']) != 2
        or data['policy_source'] != 'actual_game_native_planner_reference'
        or not all(ep['valid_reference_lap'] for ep in data['episodes'])):
    raise RuntimeError('Two strict clean native TRAIN laps are required; all attempts are retained')
checked = [meta['steps'] for meta, arrays in dataset_episodes(root, GameEnv().obs_space)]
if len(checked) != 2:
    raise RuntimeError('Native dataset did not pass full action/frame/source validation')
print(json.dumps({'native_collection_gate': 'passed', 'steps_per_episode': checked,
    'reference_only': True, 'fixed_reset_diversity_claim': False}))
PYCODE
run_python -m corsa_learning.train --backend game --tracks rwanda_official_short \
  --model size1m --platform cuda --batch-size 8 --batch-length 64 \
  --train-ratio 32 --steps 1600 --max-updates 3 --max-episode-steps 9000 \
  --initial-speed-mps 5 --logdir "$run_dir/bootstrap"
"$python" - "$run_dir" <<'PYCODE'
import json, math, pathlib, sys
from corsa_learning.common import validate_training_dataset
from corsa_learning.evaluate import checkpoint_digest
root = pathlib.Path(sys.argv[1])
run = json.load(open(root / 'bootstrap/run.json'))
summary = json.load(open(root / 'bootstrap/summary.json'))
validate_training_dataset(run, root / 'demonstrations')
if (summary['model'] != 'size1m' or summary['backend'] != 'game'
        or summary['updates'] != 3 or summary['new_updates'] != 3
        or not all(math.isfinite(v) for v in summary['last_metrics'].values())
        or summary['last_metrics']['opt/update_rms'] <= 0):
    raise RuntimeError('Fresh native size1m bootstrap did not pass')
checkpoint = pathlib.Path(summary['checkpoint'])
(root / 'summary.json').write_text(json.dumps({'kind': 'native_collection_and_fresh_bootstrap',
    'status': 'passed', 'reference_laps': 2, 'native_updates': 3, 'behavior_cloning_updates': 0,
    'checkpoint_sha256': checkpoint_digest(checkpoint), 'old_synthetic_weights_used': False,
    'driving_success_claim': False, 'automatic_continuation': False}, indent=2) + '\n')
PYCODE
date -u +'%Y-%m-%dT%H:%M:%SZ' > "$run_dir/completed-time.txt"
