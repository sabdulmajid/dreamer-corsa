#!/usr/bin/env bash
# Run from the project root with the grid JSON and a fresh output directory.
set -euo pipefail
grid="$(realpath "$1")"
mkdir "$2"
out="$(realpath "$2")"
root="$PWD"
cd vendor/librecorsa
ln -s "$PWD/scripts/lib/decode-meshopt-glb.mjs" "$out/decode-meshopt-glb.mjs"
node_modules/esbuild/bin/esbuild "$root/scripts/pace/train.ts" --bundle --platform=node --log-level=error --outfile="$out/train.cjs" --tsconfig=tsconfig.json
"$root/node_modules/node/bin/node" "$out/train.cjs" "$grid" "$out" | tee "$out/results.jsonl"
