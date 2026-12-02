"""Record or verify every file of a stopped source learner without changing it."""
import argparse
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("learner", type=Path)
parser.add_argument("manifest", type=Path)
parser.add_argument("--verify", action="store_true")
parser.add_argument("--checkpoint-sha256", required=True)
args = parser.parse_args()
root = args.learner.resolve()
latest = (root / "ckpt/latest").read_text().strip()
if not latest or Path(latest).name != latest:
    raise ValueError("Invalid source checkpoint folder")
checkpoint_hash = hashlib.sha256()
agents = sorted((root / "ckpt" / latest).glob("agent*.pkl"))
if not agents:
    raise ValueError("Source learner has no agent checkpoint")
for file in agents:
    checkpoint_hash.update(file.read_bytes())
if checkpoint_hash.hexdigest() != args.checkpoint_sha256:
    raise ValueError("Source learner differs from the approved checkpoint digest")
files = {}
for file in sorted(root.rglob("*")):
    if file.is_file():
        digest = hashlib.sha256()
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        files[file.relative_to(root).as_posix()] = digest.hexdigest()
snapshot = {"checkpoint_sha256": checkpoint_hash.hexdigest(), "files": files}
if args.verify:
    if json.loads(args.manifest.read_text()) != snapshot:
        raise ValueError("Original learner changed during the demonstration-assisted stage")
    print(json.dumps({"source_unchanged": True, "files_verified": len(files)}))
else:
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(snapshot, indent=2) + "\n")
    print(json.dumps({"source_recorded": True, "files_recorded": len(files)}))
