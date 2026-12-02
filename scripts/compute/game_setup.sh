#!/usr/bin/env bash
# CPU-only preparation of the original app. This is not a renderer or driving result.
set -euo pipefail
: "${SLURM_JOB_ID:?Run through the scheduler}"
: "${DC_PROJECT_ROOT:?Set persistent project root}"
: "${DC_RUN_ID:?Set a unique setup run ID}"
app_dir="$DC_PROJECT_ROOT/game-app"
run_dir="$DC_PROJECT_ROOT/runs/$DC_RUN_ID"
mkdir -p "$run_dir" "$DC_PROJECT_ROOT/cache/npm"
exec 9>"$DC_PROJECT_ROOT/.game-setup.lock"
flock -n 9 || { echo 'Another app setup holds the lock.' >&2; exit 73; }
exec > >(tee -a "$run_dir/setup.log") 2>&1
export PATH="$DC_PROJECT_ROOT/source/node_modules/node/bin:$PATH"
export npm_config_cache="$DC_PROJECT_ROOT/cache/npm"
export NEXT_TELEMETRY_DISABLED=1
export NEXT_PUBLIC_ONLINE_API=''
export NEXT_PUBLIC_HOSTED_CONTENT=0
export NODE_OPTIONS='--max-old-space-size=12288'
date -u +'%Y-%m-%dT%H:%M:%SZ' > "$run_dir/start-time.txt"
printf '%s\n' "$SLURM_JOB_ID" > "$run_dir/job-id.txt"
node --version > "$run_dir/node-version.txt"
npm --version > "$run_dir/npm-version.txt"
cd "$app_dir"
sha256sum package-lock.json > "$run_dir/package-lock.sha256"
npm ci --no-audit --no-fund
npm run build
sha256sum package-lock.json > "$run_dir/package-lock-after.sha256"
cmp "$run_dir/package-lock.sha256" "$run_dir/package-lock-after.sha256"
node --input-type=module - "$run_dir" <<'JSCODE'
import fs from 'node:fs';
import path from 'node:path';
const run = process.argv[2];
fs.writeFileSync(path.join(run, 'summary.json'), JSON.stringify({
  kind: 'actual_app_cpu_setup', status: 'complete', training_enabled: false,
  data_collection_enabled: false, rendering_verified: false,
  next_public_online_api: '', next_public_hosted_content: 0,
  source_kind: 'clean_upstream_base_before_research_patch',
  app_upstream_commit: 'db2ae4b0a8c8fd25ee3ecc0c6f17a64ff29a2580'
}, null, 2) + '\n');
JSCODE
date -u +'%Y-%m-%dT%H:%M:%SZ' > "$run_dir/completed-time.txt"
