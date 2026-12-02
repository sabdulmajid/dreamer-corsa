"""Package a byte-identical native agent for evaluation, without replay data."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import tarfile
import tempfile


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("learner_directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", default="checkpoint")
    parser.add_argument("--expected-checkpoint-sha256")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.name):
        parser.error("name must contain only letters, digits, hyphens, or underscores")
    source = args.learner_directory
    latest = (source / "ckpt/latest").read_text().strip()
    if not latest or Path(latest).name != latest:
        raise ValueError("Invalid checkpoint folder name")
    original = source / "ckpt" / latest
    agents = sorted(original.glob("agent*.pkl"))
    if not agents or not (original / "done").is_file():
        raise ValueError("No complete native agent checkpoint")
    run = json.loads((source / "run.json").read_text())
    run["logdir"] = "."
    config, count = re.subn(r"(?m)^logdir:.*$", "logdir: .", (source / "config.yaml").read_text())
    if count != 1:
        raise ValueError("Expected exactly one top-level logdir in config.yaml")
    public_run = json.dumps(run, indent=2) + "\n"
    if any(marker in public_run + config for marker in ("/mnt/", "/home/", "/Users/")):
        raise ValueError("Unexpected private path remains in checkpoint metadata")
    with tempfile.TemporaryDirectory(prefix="corsa-checkpoint-") as temporary:
        package = Path(temporary) / args.name
        checkpoint = package / "ckpt" / latest
        checkpoint.mkdir(parents=True)
        (package / "run.json").write_text(public_run)
        (package / "config.yaml").write_text(config)
        shutil.copyfile(source / "ckpt/latest", package / "ckpt/latest")
        shutil.copyfile(original / "done", checkpoint / "done")
        files = {}
        native_digest = hashlib.sha256()
        for agent in agents:
            target = checkpoint / agent.name
            shutil.copyfile(agent, target)
            assert digest(agent) == digest(target)
            files[str(target.relative_to(package))] = {"sha256": digest(target), "bytes": target.stat().st_size}
            native_digest.update(agent.read_bytes())
        if args.expected_checkpoint_sha256 and native_digest.hexdigest() != args.expected_checkpoint_sha256:
            raise ValueError("Checkpoint bytes do not match the expected evaluation digest")
        manifest = {
            "kind": "native_dreamer_evaluation_checkpoint",
            "native_agent_bytes_unchanged": True,
            "native_checkpoint_sha256": native_digest.hexdigest(),
            "replay_included": False,
            "supports_training_resume": False,
            "source": run.get("source"),
            "training_source_segments": run.get("training_source_segments", []),
            "sanitization": [
                {"file": "run.json", "field": "logdir", "new_value": "."},
                {"file": "config.yaml", "field": "logdir", "new_value": "."},
            ],
            "files": files,
            "note": "Native agent state is preserved in full. Separate replay and step files are omitted.",
        }
        (package / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        def public_metadata(info):
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mtime = 0
            return info
        with args.out.open("wb") as destination:
            with gzip.GzipFile(filename="", mode="wb", fileobj=destination, mtime=0) as compressed:
                with tarfile.open(fileobj=compressed, mode="w") as archive:
                    archive.add(package, arcname=args.name, filter=public_metadata)
    print(json.dumps({"archive": str(args.out), "bytes": args.out.stat().st_size,
                      "sha256": digest(args.out), "checkpoint_sha256": native_digest.hexdigest()}))


if __name__ == "__main__":
    main()
