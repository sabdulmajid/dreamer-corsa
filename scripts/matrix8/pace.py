"""Try one fixed change to road-edge cruise speed on the four reserved layouts."""
import argparse
import json
from pathlib import Path

from corsa_env import ROOT
from corsa_learning.transfer import digest, read
from scripts.evidence.audit_game import require
from scripts.transfer6 import drive

PLAN = ROOT / 'evidence/matrix8/pace/plan.json'
PLAN_SHA = '4be891c9745e9d140a190a43057392d85431b5385e685d5b471b6a005a78de6d'
FOLDERS = {0:'park', 1:'switch', 9:'north', 19:'south'}


def gate(out, plan, protocol):
    """Block both repeats unless both development runs met the plan."""
    sources = {}
    for road in plan['training_roads']:
        run = out / FOLDERS[road['seed']]
        audit = read(run / 'audit.json')
        replay = read(run / 'replay.json')
        session = read(run / 'protocol.json')
        require(session['manifest']['seed'] == road['seed'] and audit['split'] == 'train'
                and audit['frozen_protocol_sha256'] == drive.freeze_digest(protocol)
                and audit['protocol_sha256'] == digest(run / 'protocol.json')
                and audit['replay_sha256'] == digest(run / 'replay.json')
                and audit['state_log_sha256'] == digest(run / 'states.jsonl')
                and audit['raw_trajectory_sha256'] == digest(run / 'trajectory.npz')
                and replay['all_recorded_outputs_exact'] and audit['replay_exact']
                and audit['native_valid_lap'] and audit['termination_reason'] == 'lap_complete'
                and audit['contact_s'] == audit['off_track_s'] == 0
                and 0 < audit['native_lap_ms'] < road['beat_ms'], 'Repeat conditions not met')
        sources[road['name']] = digest(run / 'audit.json')
    return sources


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('prepare','drive','verify','freeze'))
    p.add_argument('learner', type=Path)
    p.add_argument('folder', type=Path)
    p.add_argument('--track', type=Path)
    args = p.parse_args()
    plan = read(PLAN)
    require(digest(PLAN) == PLAN_SHA, 'Plan differs')
    original = ROOT / plan['camera']
    require(digest(original) == plan['camera_sha256'], 'Calibration differs')
    wanted = {**read(original), 'cruise':plan['new_cruise_mps']}
    args.calibration = args.folder / 'camera.json'
    args.freeze = args.folder / 'freeze.json'
    start = args.folder / 'start.json'
    if args.mode == 'prepare':
        args.folder.mkdir()
        drive.save(args.calibration, wanted)
    require(read(args.calibration) == wanted, 'Changed fitted parameters')
    protocol = drive.protocol(args.learner, args.calibration)
    protocol.update(plan_sha256=PLAN_SHA, launcher_sha256=digest(__file__),
        drivers=['calibrated'], reporting='Higher cruise speed. Development and repeat trials only.')
    if args.mode == 'prepare':
        drive.save(start, protocol)
        return
    require(protocol == read(start), 'Weights or sources changed')
    if args.mode == 'freeze':
        protocol['passed_training'] = gate(args.folder, plan, protocol)
        drive.save(args.freeze, protocol)
        return
    if args.track is None:
        p.error('Specify a circuit for a drive or verification')
    test = read(args.track / 'manifest.json')['split'] == 'test'
    meta = drive.course_record(args.track, test)
    if test:
        protocol['passed_training'] = gate(args.folder, plan, protocol)
        require(protocol == read(args.freeze), 'Training evidence or freeze differs')
    verify = args.mode == 'verify'
    args.mode = 'test' if test else 'pilot'
    args.out = args.folder / FOLDERS[meta['seed']]
    args.driver = 'calibrated'
    if verify:
        drive.verify(args, meta, protocol)
    else:
        drive.run(args, meta, protocol)


if __name__ == '__main__':
    main()
