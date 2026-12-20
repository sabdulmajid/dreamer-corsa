"""Control for Road Edges. Change only Early Brake's requested speed on training roads.

Use a separate Python process for each drive and replay. See evidence/controls.
"""
import argparse
from pathlib import Path
from unittest.mock import patch

import jax.numpy as jnp

from corsa_env import ROOT
from corsa_learning import visual_actor
from corsa_learning.transfer import digest, read
from scripts.evidence.audit_game import require
from scripts.transfer6 import drive
from scripts.transfer6.fit import DATA
from scripts.variants.development import save_check

ROADS = {'arc-park': 'dc_arc_b929ad63d39b0c50', 'switchback': 'dc_arc_fce3902a4cd7464d'}
BASE = ROOT / 'evidence/transfer/freeze.json'


def replace_speed(estimates, cruise):
    """Column 0 is the original signed curvature in units of 0.01 per metre."""
    curve = estimates[:, 0]
    target = jnp.clip(cruise - 4 * jnp.abs(curve), 21., 32.)
    return jnp.stack([curve, target - 20.], axis=1)


def speed_only(cruise):
    # The pinned PolicyReadout imports this one function during construction.
    # Scope the replacement to this CLI process, including an independent replay.
    original = visual_actor.camera

    def camera(weights, images):
        return replace_speed(original(weights, images), cruise)

    return patch.object(visual_actor, 'camera', camera)


def protocol(learner, calibration):
    base = drive.protocol(learner, calibration)
    require(base == read(BASE) and base['train_data_sha256'] == DATA,
            'Expected the frozen Early Brake checkpoint and training calibration')
    return dict(base_commit='7b7d8301ca21f867cd450880ffc479137293fc2b',
                simulator_commit='910669354127b71c3905c8cae0d31aefb695532a',
                base_protocol_sha256=digest(BASE), script_sha256=digest(Path(__file__)),
                inputs=base['inputs'], initial_speed_mps=base['initial_speed_mps'],
                policy_seed=base['policy_seed'], environment_seed=base['environment_seed'],
                action_readout=base['action_readout'], max_actions=base['max_actions'],
                driver='speed-only', split='train', roads=ROADS,
                checkpoint=base['checkpoint'], attempts_per_road=1,
                difference='Use the Road Edges target speed rule with Early Brake curvature.',
                measurements='One development drive per training road. No native video in pilot mode.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('learner', 'calibration', 'courses', 'folder'):
        p.add_argument(key, type=Path)
    p.add_argument('road', choices=ROADS)
    p.add_argument('--verify', action='store_true')
    args = p.parse_args()
    frozen = protocol(args.learner, args.calibration)
    args.driver, args.mode = frozen['driver'], 'pilot'
    args.track = args.courses / ROADS[args.road]
    args.out = args.folder / args.road
    manifest = drive.course_record(args.track, test=False)
    require(manifest['split'] == 'train' and manifest['track_id'] in DATA,
            'Expected an exposed training layout')
    args.folder.mkdir(parents=True, exist_ok=True)
    save_check(args.folder / 'protocol.json', frozen)
    with speed_only(read(args.calibration)['cruise']):
        operation = drive.verify if args.verify else drive.run
        operation(args, manifest, frozen)


if __name__ == '__main__':
    main()
