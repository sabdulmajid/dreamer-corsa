"""Run the archived RISE speed adjustment on the four existing generated circuits."""
import argparse
from pathlib import Path

from corsa_env import ROOT
from corsa_learning.transfer import digest, identity, read
from scripts.evidence.audit_game import require
from scripts.transfer6 import drive


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('learner', type=Path)
    p.add_argument('track', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--verify', action='store_true')
    args = p.parse_args()

    src = ROOT / 'evidence/speed/calibration.json'
    registered = read(src)
    checkpoint = identity(args.learner)
    require(checkpoint == dict(checkpoint_id=checkpoint['checkpoint_id'],
        checkpoint_sha256=registered['checkpoint_sha256'],
        config_sha256=registered['config_sha256'],
        training_sha256=registered['training_run_sha256']), 'Wrong actor or source')
    test = read(args.track / 'manifest.json')['split'] == 'test'
    require(not (args.smoke and test), 'Smoke checks use training layouts only')
    meta = drive.course_record(args.track, test)
    require(not args.smoke or meta['seed'] == 0, 'Smoke checks use Arc Park only')
    args.driver = 'rise-speed-adjustment'
    args.calibration = None  # The adjustment is in the registered camera weights.
    args.freeze = args.out.parent / 'attempts.json'
    # The existing training-road runner calls a full drive without video a pilot.
    args.mode = 'smoke' if args.smoke else ('test' if test else 'pilot')
    freeze = dict(checkpoint=checkpoint, calibration_record=digest(src), driver=args.driver,
        source_sha256={path:digest(ROOT/path) for path in (*drive.SOURCES, 'scripts/matrix8/roads.py')},
        tracks=[0, 1, 9, 19], initial_speed_mps=5, policy_seed=1, environment_seed=1,
        action_readout='mean', max_actions=25 if args.smoke else 6500, training=False,
        prior_tests_disclosed=True, scoring='Native timing and contact/departure checks from reset')
    if args.verify:
        drive.verify(args, meta, freeze)
    else:
        drive.run(args, meta, freeze)


if __name__ == '__main__':
    main()
