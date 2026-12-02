#!/usr/bin/env bash
# Build a frozen original-app archive on a CPU allocation before GPU use.
set -euo pipefail
: "${SLURM_JOB_ID:?Run through the scheduler}"
: "${DC_PROJECT_ROOT:?Set persistent project root}"
: "${DC_RUN_ID:?Set a unique build run ID}"
: "${DC_GAME_ARCHIVE:?Set a frozen git archive path}"
: "${DC_GAME_ARCHIVE_SHA256:?Set the archive digest}"
: "${DC_GAME_COMMIT:?Set the original-app source commit}"
app_dir="$DC_PROJECT_ROOT/game-app"
run_dir="$DC_PROJECT_ROOT/runs/$DC_RUN_ID"
mkdir -p "$run_dir" "$app_dir" "$DC_PROJECT_ROOT/cache/npm"
exec 9>"$DC_PROJECT_ROOT/.game-setup.lock"
flock -n 9 || { echo 'Another app build holds the lock.' >&2; exit 73; }
exec > >(tee -a "$run_dir/setup.log") 2>&1
export PATH="$DC_PROJECT_ROOT/source/node_modules/node/bin:$PATH"
export npm_config_cache="$DC_PROJECT_ROOT/cache/npm"
export NEXT_TELEMETRY_DISABLED=1 NEXT_PUBLIC_ONLINE_API='' NEXT_PUBLIC_HOSTED_CONTENT=0
export NODE_OPTIONS='--max-old-space-size=12288'
date -u +'%Y-%m-%dT%H:%M:%SZ' > "$run_dir/start-time.txt"
printf '%s\n' "$SLURM_JOB_ID" > "$run_dir/job-id.txt"
printf '%s  %s\n' "$DC_GAME_ARCHIVE_SHA256" "$DC_GAME_ARCHIVE" | sha256sum -c -
previous_lock=''
if [[ -f "$app_dir/package-lock.json" ]]; then
  previous_lock="$(sha256sum "$app_dir/package-lock.json" | cut -d' ' -f1)"
fi
tar -xf "$DC_GAME_ARCHIVE" -C "$app_dir"
cd "$app_dir"
new_lock="$(sha256sum package-lock.json | cut -d' ' -f1)"
if [[ "$previous_lock" != "$new_lock" || ! -d node_modules ]]; then
  npm ci --no-audit --no-fund
fi
npm run build
"$DC_PROJECT_ROOT/env/venv/bin/python" "$DC_PROJECT_ROOT/setup-source/game_static_server.py" \
  "$app_dir/out" --check > "$run_dir/static-export-check.json"
node --input-type=module - "$app_dir" "$run_dir" <<'JSCODE'
import fs from 'node:fs';
import path from 'node:path';
const [app, run] = process.argv.slice(2);
const result = {kind: 'actual_app_cpu_build', status: 'complete',
  app_commit: process.env.DC_GAME_COMMIT, archive_sha256: process.env.DC_GAME_ARCHIVE_SHA256,
  next_build_id: fs.readFileSync(path.join(app, '.next/BUILD_ID'), 'utf8').trim(),
  next_public_online_api: '', next_public_hosted_content: 0, training_enabled: false,
  data_collection_enabled: false, rendering_verified: false};
for (const file of [path.join(app, 'game-build.json'), path.join(run, 'summary.json')])
  fs.writeFileSync(file, JSON.stringify(result, null, 2) + '\n');
JSCODE
date -u +'%Y-%m-%dT%H:%M:%SZ' > "$run_dir/completed-time.txt"
