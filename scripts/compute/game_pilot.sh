#!/usr/bin/env bash
# One fresh-model original-game integration pilot, with no automatic continuation.
set -euo pipefail
: "${SLURM_JOB_ID:?Run inside a scheduler allocation}"
: "${DC_PROJECT_ROOT:?Set persistent project root}"
: "${DC_RUN_ID:?Set a new run ID}"
: "${DC_GAME_COMMIT:?Set the exact built app commit}"
source_dir="$DC_PROJECT_ROOT/source"
env_dir="$DC_PROJECT_ROOT/env"
app_dir="$DC_PROJECT_ROOT/game-app"
run_dir="$DC_PROJECT_ROOT/runs/$DC_RUN_ID"
mkdir -p "$run_dir"
exec 9>"$DC_PROJECT_ROOT/.pilot.lock"
flock -n 9 || { echo 'Another project GPU job holds the lock.' >&2; exit 73; }
exec 8>"$DC_PROJECT_ROOT/.game-setup.lock"
flock -n 8 || { echo 'The original app is still being built.' >&2; exit 73; }
exec > >(tee -a "$run_dir/stage.log") 2>&1
test ! -e "$run_dir/learner"
export XDG_CACHE_HOME="$DC_PROJECT_ROOT/cache" PLAYWRIGHT_BROWSERS_PATH="$env_dir/browsers"
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.18
export JAX_COMPILATION_CACHE_DIR="$DC_PROJECT_ROOT/cache/jax"
export JAX_COMPILATION_CACHE_MAX_SIZE=4294967296
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export LD_LIBRARY_PATH="$env_dir/browser-libs/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$source_dir/python" DC_SOURCE_STATE_FILE="$DC_PROJECT_ROOT/source-state.json"
export NEXT_TELEMETRY_DISABLED=1 NEXT_PUBLIC_ONLINE_API='' HOSTED_CONTENT=0
export DC_GAME_VERIFY_GPU=1 DC_RUN_DIR="$run_dir"
export CORSA_GAME_URL='http://127.0.0.1:3015/play?sim=main&lc26engine=rigid&track=rwanda_official_short&research=1'
python="$env_dir/venv/bin/python"
node_bin="$source_dir/node_modules/node/bin/node"
cd "$source_dir"
"$python" - "$app_dir/game-build.json" "$DC_SOURCE_STATE_FILE" <<'PYCODE'
import json, os, sys
build, source = [json.load(open(file)) for file in sys.argv[1:]]
if (build['status'] != 'complete' or build['app_commit'] != os.environ['DC_GAME_COMMIT']
        or build['app_commit'] != source['simulator_commit']
        or build['next_public_online_api'] != '' or build['hosted_content'] != 0):
    raise RuntimeError('App build does not match the frozen source and offline RISE profile')
PYCODE
cp "$DC_SOURCE_STATE_FILE" "$run_dir/source-state.json"
cp "$app_dir/game-build.json" "$run_dir/game-build.json"
date -u +'%Y-%m-%dT%H:%M:%SZ' > "$run_dir/start-time.txt"
printf '%s\n' "$SLURM_JOB_ID" > "$run_dir/job-id.txt"
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv > "$run_dir/gpu.csv"
nvidia-smi --query-gpu=timestamp,uuid,memory.used,utilization.gpu --format=csv -l 2 > "$run_dir/gpu-samples.csv" &
monitor_pid=$!
app_pid=''
cleanup() { kill "$monitor_pid" ${app_pid:+"$app_pid"} 2>/dev/null || true; }
trap cleanup EXIT
"$python" scripts/compute/jax_smoke.py --out "$run_dir/jax.json"
export CORSA_CHROME_PATH="$("$node_bin" -e 'import("playwright-core").then(({chromium})=>console.log(chromium.executablePath()))')"
"$node_bin" scripts/compute/webgl_smoke.mjs --out "$run_dir/webgl.json"
export CORSA_CHROME_ARGS="$("$node_bin" --input-type=module -e 'import fs from "node:fs"; const d=JSON.parse(fs.readFileSync(process.argv[1],"utf8")); if(!d.accepted) process.exit(1); console.log(JSON.stringify(d.attempts.find(a=>a.hardware).args));' "$run_dir/webgl.json")"
(cd "$app_dir" && exec "$node_bin" node_modules/next/dist/bin/next start --hostname 127.0.0.1 --port 3015) > "$run_dir/app.log" 2>&1 &
app_pid=$!
"$python" - <<'PYCODE'
import time, urllib.request
for attempt in range(60):
    try:
        with urllib.request.urlopen('http://127.0.0.1:3015', timeout=2) as response:
            if response.status == 200:
                break
    except Exception:
        time.sleep(.5)
else:
    raise RuntimeError('Original app server did not become ready')
PYCODE
"$python" scripts/compute/game_smoke.py --out "$run_dir/control-smoke" --steps 50 --require-nvidia
"$python" -m corsa_learning.train --backend game --tracks rwanda_official_short \
  --model debug --platform cuda --steps 128 --max-updates 3 --max-episode-steps 128 \
  --initial-speed-mps 5 --logdir "$run_dir/learner"
"$python" - "$run_dir/learner/summary.json" <<'PYCODE'
import json, math, sys
summary = json.load(open(sys.argv[1]))
if summary['backend'] != 'game' or summary['updates'] != 3 or summary['new_updates'] != 3:
    raise RuntimeError('Expected three fresh actual-game Dreamer updates')
metrics = summary['last_metrics']
if not all(math.isfinite(x) for x in metrics.values()) or metrics['opt/update_rms'] <= 0:
    raise RuntimeError('Fresh actual-game Dreamer did not change parameters with finite metrics')
PYCODE
"$python" -m corsa_learning.evaluate --backend game --tracks rwanda_official_short \
  --platform cuda --checkpoint "$run_dir/learner/ckpt" --logdir "$run_dir/evaluation" \
  --episodes 1 --max-episode-steps 64 --initial-speed-mps 5 --action-readout mean --predictions
"$python" - "$run_dir" <<'PYCODE'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
evaluation = json.load(open(root / 'evaluation/evaluation.json'))
recording = json.load(open(root / 'evaluation/episode-000/native-canvas.json'))
if (evaluation['backend'] != 'game' or evaluation['training_updates'] != 3
        or evaluation['teacher_enabled'] is not False or recording['frames'] != 65
        or recording['canvas_dimensions'] != [1280,720,3]):
    raise RuntimeError('Native checkpoint evaluation or canvas recording failed')
(root / 'summary.json').write_text(json.dumps({'kind': 'actual_game_gpu_pilot',
    'status': 'passed', 'fresh_dreamer_updates': 3, 'evaluation_steps': 64,
    'checkpoint_sha256': evaluation['checkpoint_sha256'], 'old_synthetic_weights_used': False,
    'automatic_continuation': False, 'driving_success_claim': False}, indent=2) + '\n')
PYCODE
date -u +'%Y-%m-%dT%H:%M:%SZ' > "$run_dir/completed-time.txt"
