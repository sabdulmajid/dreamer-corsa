#!/usr/bin/env bash
# From the root of the project, with the LC26 research server running.
set -euo pipefail
: "${1:?Specify a new output directory}"
: "${CORSA_GAME_URL:?Start the LibreCorsa research server first}"
export PATH="$PWD/node_modules/node/bin:$PATH"
export PYTHONPATH="$PWD/python"
mkdir "$1"
out="$(realpath "$1")"
python - "$out" <<'PY'
import json
import sys
from pathlib import Path
settings = json.loads(Path("evidence/pace/selected.json").read_text())
if len(settings) != 4:
    raise ValueError("Expected four RISE training configurations")
for i, grid in enumerate(settings, 1):
    (Path(sys.argv[1]) / f"grid{i:02d}.json").write_text(json.dumps(grid))
PY
for i in 01 02 03 04; do
  echo "Fitting RISE candidate $i of 04"
  bash scripts/pace/search.sh "$out/grid$i.json" "$out/fit$i"
  echo "Recording race$i in LibreCorsa"
  python -u scripts/pace/drive.py "$out/fit$i/"*.json "$out/race$i"
done
echo "Checking each recording and writing the training data"
python scripts/pace/prepare_motion.py "$out" "$out/high-speed-data" --fresh
