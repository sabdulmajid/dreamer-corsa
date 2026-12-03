#!/usr/bin/env bash
# Check native visual readiness and collection speed. This stage never trains.
set -euo pipefail
: "${DC_PROJECT_ROOT:?Set persistent project root}"
source "$DC_PROJECT_ROOT/source/scripts/compute/game_runtime.sh" render_probe
run_python scripts/compute/game_smoke.py --out "$run_dir/control-smoke" --steps 50 --require-nvidia
run_python -m corsa_learning.collect_game --logdir "$run_dir/throughput-probe" \
  --game-url "$CORSA_GAME_URL" --episodes 1 --seed 1000 \
  --max-episode-steps 128 --max-wall-seconds 120
"$python" - "$run_dir" <<'PYCODE'
import json, os, pathlib, sys
from corsa_env.game import GameEnv
from corsa_learning.demonstrations import dataset_episodes
root = pathlib.Path(sys.argv[1])
data = json.load(open(root / 'throughput-probe/dataset.json'))
checked = [metadata for metadata, arrays in dataset_episodes(root / 'throughput-probe', GameEnv().obs_space)]
if data['status'] != 'complete' or len(checked) != 1 or checked[0]['steps'] != 128:
    raise RuntimeError('Bounded native collection-rate check did not complete')
episode = data['episodes'][0]['result']
capture = json.load(open(root / 'control-smoke/summary.json'))
(root / 'summary.json').write_text(json.dumps({'kind': 'native_render_and_collection_probe',
    'software_checks': 'passed', 'app_commit': os.environ['DC_GAME_COMMIT'],
    'visual_review_required': True, 'training_enabled': False,
    'reference_steps': 128, 'reference_actions_per_second': 128 / episode['action_loop_wall_seconds'],
    'reference_loop_wall_seconds': episode['action_loop_wall_seconds'],
    'action_frames_per_second_with_native_video': capture['action_frames_per_second_with_native_video'],
    'full_lap_claim': False, 'automatic_continuation': False}, indent=2) + '\n')
PYCODE
date -u +'%Y-%m-%dT%H:%M:%SZ' > "$run_dir/completed-time.txt"
