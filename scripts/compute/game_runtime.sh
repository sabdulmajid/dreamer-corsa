#!/usr/bin/env bash
# Shared runtime for bounded native-game stages. Source this from a stage script.
set -euo pipefail
: "${SLURM_JOB_ID:?Run inside a scheduler allocation}"
: "${DC_PROJECT_ROOT:?Set persistent project root}"
: "${DC_RUN_ID:?Set a new run ID}"
: "${DC_GAME_COMMIT:?Set the exact original app commit}"
: "${DC_VALIDATED_PILOT:?Set the completed hardware/software pilot directory}"
runtime_mode="${1:-production}"
if [[ "$runtime_mode" == production ]]; then
  : "${DC_FIDELITY_CHECK:?Set the passed fidelity check JSON for this app commit}"
elif [[ "$runtime_mode" != render_probe ]]; then
  echo 'Unknown native runtime mode.' >&2; exit 64
fi
source_dir="$DC_PROJECT_ROOT/source"
env_dir="$DC_PROJECT_ROOT/env"
app_dir="$DC_PROJECT_ROOT/game-app"
run_dir="$DC_PROJECT_ROOT/runs/$DC_RUN_ID"
mkdir -p "$run_dir"
exec 9>"$DC_PROJECT_ROOT/.pilot.lock"
flock -n 9 || { echo 'Another project GPU job holds the lock.' >&2; exit 73; }
exec 8>"$DC_PROJECT_ROOT/.game-setup.lock"
flock -n 8 || { echo 'The original app is being built.' >&2; exit 73; }
test ! -e "$run_dir/stage-started.txt"
date -u +'%Y-%m-%dT%H:%M:%SZ' > "$run_dir/stage-started.txt"
exec > >(tee -a "$run_dir/stage.log") 2>&1
export XDG_CACHE_HOME="$DC_PROJECT_ROOT/cache" PLAYWRIGHT_BROWSERS_PATH="$env_dir/browsers"
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.18
export JAX_COMPILATION_CACHE_DIR="$DC_PROJECT_ROOT/cache/jax" JAX_COMPILATION_CACHE_MAX_SIZE=4294967296
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export LD_LIBRARY_PATH="$env_dir/browser-libs/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$source_dir/python" DC_SOURCE_STATE_FILE="$DC_PROJECT_ROOT/source-state.json"
export NEXT_TELEMETRY_DISABLED=1 NEXT_PUBLIC_ONLINE_API='' NEXT_PUBLIC_HOSTED_CONTENT=0
export DC_GAME_VERIFY_GPU=1 DC_RUN_DIR="$run_dir"
python="$env_dir/venv/bin/python"
node_bin="$source_dir/node_modules/node/bin/node"
cd "$source_dir"
"$python" - "$app_dir/game-build.json" "$DC_SOURCE_STATE_FILE" "${DC_FIDELITY_CHECK:-}" "$DC_VALIDATED_PILOT/summary.json" "$runtime_mode" <<'PYCODE'
import json, os, sys
build, source = [json.load(open(file)) for file in sys.argv[1:3]]
pilot = json.load(open(sys.argv[4]))
commit = os.environ['DC_GAME_COMMIT']
if (build['status'] != 'complete' or build['app_commit'] != commit
        or source['simulator_commit'] != commit or build['next_public_online_api'] != ''
        or build['next_public_hosted_content'] != 0):
    raise RuntimeError('Original app build differs from the declared native TRAIN source')
if sys.argv[5] == 'production':
    fidelity = json.load(open(sys.argv[3]))
    if fidelity.get('status') != 'passed' or fidelity.get('app_commit') != commit:
        raise RuntimeError('Native visual readiness has not passed for this exact source')
if pilot.get('status') != 'passed' or pilot.get('kind') != 'actual_game_gpu_pilot':
    raise RuntimeError('The actual-game GPU software pilot has not passed')
PYCODE
cp "$DC_SOURCE_STATE_FILE" "$run_dir/source-state.json"
cp "$app_dir/game-build.json" "$run_dir/game-build.json"
if [[ "$runtime_mode" == production ]]; then cp "$DC_FIDELITY_CHECK" "$run_dir/fidelity-check.json"; fi
printf '%s\n' "$SLURM_JOB_ID" > "$run_dir/job-id.txt"
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv > "$run_dir/gpu.csv"
nvidia-smi --query-gpu=timestamp,uuid,memory.used,utilization.gpu --format=csv -l 2 > "$run_dir/gpu-samples.csv" &
monitor_pid=$!
app_pid=''
active_python_pid=''
cleanup() { kill "$monitor_pid" ${app_pid:+"$app_pid"} 2>/dev/null || true; }
trap cleanup EXIT
handle_term() {
  trap - TERM INT
  if [[ -n "$active_python_pid" ]]; then
    kill -TERM "$active_python_pid" 2>/dev/null || true
    wait "$active_python_pid" 2>/dev/null || true
  fi
  exit 143
}
trap handle_term TERM INT
run_python() {
  local child_status
  "$python" "$@" <&0 &
  active_python_pid=$!
  if wait "$active_python_pid"; then child_status=0; else child_status=$?; fi
  active_python_pid=''
  return "$child_status"
}
export CORSA_CHROME_PATH="$("$node_bin" -e 'import("playwright-core").then(({chromium})=>console.log(chromium.executablePath()))')"
export CORSA_CHROME_ARGS="$("$node_bin" --input-type=module -e 'import fs from "node:fs"; const d=JSON.parse(fs.readFileSync(process.argv[1],"utf8")); if(!d.accepted) process.exit(1); console.log(JSON.stringify(d.attempts.find(a=>a.hardware).args));' "$DC_VALIDATED_PILOT/webgl.json")"
port="$((20000 + SLURM_JOB_ID % 20000))"
export CORSA_GAME_URL="http://127.0.0.1:$port/play?sim=main&lc26engine=rigid&track=rwanda_official_short&research=1"
"$python" scripts/compute/game_static_server.py "$app_dir/out" --port "$port" > "$run_dir/app.log" 2>&1 &
app_pid=$!
"$python" - "$port" <<'PYCODE'
import sys, time, urllib.request
for attempt in range(60):
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{sys.argv[1]}/play?research=1', timeout=2) as response:
            if response.status == 200 and 'text/html' in response.headers['Content-Type']:
                break
    except Exception:
        time.sleep(.5)
else:
    raise RuntimeError('Original static game server did not become ready')
PYCODE
