"""Apply a single global target-speed calibration to a trusted Early Brake checkpoint."""
import argparse
import json
from pathlib import Path
import pickle
import shutil

import numpy as np

from corsa_learning.behavior_clone import parameter_digest
from corsa_learning.common import source_provenance, write_json
from corsa_learning.transfer import digest, read
from scripts.limit.training import STUDY, load

GAIN = 1.04


def adjust(weights):
    calibrated = {name: array.copy() for name, array in weights.items()}
    # w2 emits (signed turn, target speed in m/s minus 20). No bias term.
    calibrated["w2"][:, 1] *= GAIN
    return calibrated


def export(source, destination):
    actor = source / "actor"
    original = read(STUDY / "d-training.json")["learners"]["d"]
    ckpt = (actor / "ckpt/latest").read_text().strip()
    if (digest(actor / "ckpt" / ckpt / "agent.pkl") != original["checkpoint_sha256"] or
            digest(actor / "run.json") != original["training_run_sha256"] or
            digest(source / "camera/camera.npz") != original["camera_sha256"]):
        raise ValueError("Expected the archived Early Brake fit")
    summary, model = load(actor)
    run = read(actor / "run.json")
    block = run["training_source_segments"][-1]
    camera = block["camera"]
    old = model["visual_adapter"]["camera"]
    new = adjust(old)
    with np.load(source / "camera/camera.npz", allow_pickle=False) as archive:
        if not all(np.array_equal(value, archive[key]) for key, value in old.items()):
            raise ValueError("Inconsistent original camera")
    destination.mkdir(parents=True)
    target = destination / "actor"
    (destination / "camera").mkdir()
    weights = destination / "camera/camera.npz"
    np.savez(weights, **new)
    calibration = dict(gain=GAIN, pivot_mps=20, source_checkpoint=original["checkpoint_sha256"],
                       original_camera_sha256=original["camera_sha256"],
                       script_sha256=digest(Path(__file__)), additional_updates=0)
    camera.update(camera_sha256=digest(weights), post_fit_calibration=calibration)
    write_json(destination / "camera/camera.json", camera)
    run.update(source=source_provenance())
    out = target / "ckpt" / ckpt
    out.mkdir(parents=True)
    for name in ("ckpt/latest", f"ckpt/{ckpt}/done", "config.yaml"):
        shutil.copyfile(actor/name, target/name)
    model["visual_adapter"]["camera"] = new
    with (out / "agent.pkl").open("xb") as f:
        pickle.dump(model, f, protocol=4)
    summary.update(checkpoint_sha256=digest(out / "agent.pkl"), post_fit_calibration=calibration)
    write_json(target / "run.json", run)
    write_json(target / "summary.json", summary)
    # Reopen both snapshots. Verify every component except the speed output.
    _, before = load(actor)
    _, after = load(target)
    for include_actor in (False, True):
        if parameter_digest(before["params"], include_actor) != parameter_digest(after["params"], include_actor):
            raise ValueError("Parameter drift")
    if before["counters"] != after["counters"] or not np.array_equal(
            before["visual_adapter"]["projection"], after["visual_adapter"]["projection"]):
        raise ValueError("Controller changed")
    for k, expected in adjust(before["visual_adapter"]["camera"]).items():
        if not np.array_equal(expected, after["visual_adapter"]["camera"][k]):
            raise ValueError("Camera drift")
    return dict(**calibration, checkpoint_sha256=summary["checkpoint_sha256"],
                camera_sha256=digest(weights), training_run_sha256=digest(target / "run.json"),
                config_sha256=digest(target / "config.yaml"), settings=original["settings"],
                actor_updates=original["actor_updates"], camera_updates=original["camera_updates"],
                actor_sha256=parameter_digest(before["params"], True),
                frozen_digest=parameter_digest(before["params"]), source=run["source"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.source, args.destination), indent=2, allow_nan=False))
