"""Export four audited LC26 drives for offline training. Keep the arrays private.

PYTHONPATH=python python scripts/pace/prepare_motion.py ../pace ../pace/high-speed-data

By default race01 through race04 must match the repository audits. For newly
recorded sessions under those same names, use --fresh. It reruns the full
audit of every drive, including model replay and video checks.

With np.load('race04.npz', allow_pickle=False) as data, pair image[:-1] and
proprio[:-1] with action. The corresponding next observations are image[1:]
and proprio[1:]. Each file contains a single episode. Never join its last
observation to the first observation of another file.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from corsa_env import ROOT
from corsa_env.game_lap import valid_native_lap

sys.path.insert(0, str(ROOT))
from scripts.evidence.audit_game import TRAIN_APP_COMMIT, audit_records, read_json, require, sha256
from scripts.pace.audit_motion import TRACK, TRACK_HASH, audit as audit_motion

RUNS = ('race01', 'race02', 'race03', 'race04')
CONTROL_KEYS = ('steer', 'throttle', 'brake', 'ignitionCut')


def check_source(folder, result, audit):
    require(audit['kind'] == 'rise_motion_audit_v1' and audit['native_valid_lap'] is True
            and audit['teacher_enabled'] is False and audit['autopilot_enabled'] is False
            and audit['track_id'] == result['training_circuit'] == TRACK
            and audit['track_sha256'] == result['track_sha256'] == TRACK_HASH
            and audit['simulator'] == result['simulator'] == TRAIN_APP_COMMIT
            and audit['controller'] == result['controller'] == 'rise-motion-v1'
            and audit['vehicle'] == 'lc26' and result['valid_lap'] is True
            and audit['exact_replayed_actions'] == audit['actions'] == result['steps']
            and audit['native_lap_ms'] == result['native_ms'], 'Not an audited RISE motion lap')
    for stem, filename in [('drive', 'drive.jsonl'), ('camera', 'camera.npz'),
                           ('checkpoint', 'model.json'), ('video', 'native-canvas.mp4')]:
        key = stem + '_sha256'
        expected = audit['video']['native_video_sha256'] if stem == 'video' else audit[key]
        require(expected == result[key] == sha256(folder / filename), f'Hash mismatch: {filename}')


def align(records, frames, rgb):
    """Pair observation i with output i and the 20 applied ticks recorded at i+1."""
    count = len(records)
    require(count >= 2 and len(frames) == count and rgb.shape == (count, 64, 64, 3)
            and rgb.dtype == np.uint8, 'Camera dimensions or length mismatch')
    require(records[-1]['output'] is None, 'Unexpected action at terminal observation')
    motion = np.empty((count, 2), np.float32)
    requested = np.empty((count - 1, 2), np.float32)
    applied = np.empty((count - 1, 20, len(CONTROL_KEYS)), np.float32)
    for i, (record, frame) in enumerate(zip(records, frames)):
        state, info = record['state'], record['info']
        require(info['track_split'] == 'train' and info['track_id'] == TRACK
                and info['mode'] == 'agent' and info['teacher_enabled'] is False,
                'Unexpected track or controller')
        require(frame['frame_index'] == i == state['step_id'] == frame['step_id']
                and frame['episode_id'] == state['episode_id']
                and frame['tick'] == state['tick'] == 20 * i
                and frame['sim_time'] == state['sim_time']
                and frame['policy_rgb_sha256'] == hashlib.sha256(rgb[i].tobytes()).hexdigest(),
                f'Image is not observation {i}')
        motion[i] = state['speed_mps'], state['yaw_rate']
        if not i:
            continue
        command = records[i - 1]['output']['action']
        ticks = info['applied_controls_per_tick']
        require(command == state['requested_action'] and len(command) == 2 and len(ticks) == 20
                and all(c['requested_action'] == command and c['tick'] == 20 * (i-1) + j
                        for j, c in enumerate(ticks, 1)), f'Misaligned transition {i-1}')
        requested[i-1] = command
        applied[i-1] = [[c[key] for key in CONTROL_KEYS] for c in ticks]
    require(all(np.isfinite(x).all() for x in (motion, requested, applied))
            and np.abs(requested).max() <= 1 and np.abs(applied).max() <= 1
            and applied[:, :, 1:].min() >= 0, 'Invalid control or motion')
    return dict(image=rgb, proprio=motion, action=requested, applied=applied,
                is_first=np.arange(count) == 0, is_terminal=np.arange(count) == count-1)


def verified_audit(folder, fresh):
    # Neither mode trusts an audit supplied beside the recordings.
    require(folder.name in RUNS, 'Expected race01 through race04')
    if fresh:
        report = audit_motion(folder, require_lap=True)
        payload = (json.dumps(report, allow_nan=False, indent=2) + '\n').encode()
        return report, hashlib.sha256(payload).hexdigest()
    proof_path = ROOT / 'evidence/pace' / (folder.name + '-audit.json')
    return read_json(proof_path), sha256(proof_path)


def export_run(folder, destination, fresh=False):
    audit, proof_hash = verified_audit(folder, fresh)
    result = read_json(folder / 'result.json')
    check_source(folder, result, audit)
    with (folder / 'drive.jsonl').open() as file:
        records = [json.loads(line) for line in file]
    with (folder / 'native-canvas-frames.jsonl').open() as file:
        frames = [json.loads(line) for line in file]
    with np.load(folder / 'camera.npz', allow_pickle=False) as archive:
        arrays = align(records, frames, archive['image'])
    checked = audit_records(records)
    require(valid_native_lap(records[-1]['info']) and all(
        checked[key] == audit[key] for key in ('native_lap_ms', 'actions', 'native_ticks', 'track_id')),
        'Drive and audited outcome differ')
    path = destination / (folder.name + '.npz')
    with path.open('xb') as file:
        np.savez_compressed(file, **arrays)
    with np.load(path, allow_pickle=False) as saved:
        require(set(saved.files) == set(arrays) and all(
            saved[key].dtype == arr.dtype and np.array_equal(saved[key], arr)
            for key, arr in arrays.items()), 'Archive round trip failed')
    return dict(file=path.name, sha256=sha256(path), audit_sha256=proof_hash,
                checkpoint_sha256=audit['checkpoint_sha256'], drive_sha256=audit['drive_sha256'],
                camera_sha256=audit['camera_sha256'], native_lap_ms=checked['native_lap_ms'],
                transitions=len(arrays['action']), observations=len(arrays['image']),
                applied_ticks=checked['native_ticks'])


def prepare(root, destination, fresh=False):
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    episodes = [export_run(root / name, destination, fresh) for name in RUNS]
    require(len({ep['drive_sha256'] for ep in episodes}) == len(RUNS), 'Duplicate recording')
    report = dict(
        kind='rise_motion_transitions_v1', policy_source='rise-motion-v1',
        track=TRACK, vehicle='lc26', split='train', action_hz=25, physics_hz=500,
        privileged_reference=False, source_policy_inputs=['speed_mps', 'yaw_rate_rad_s'],
        description='Four successful motion-policy drives on the same training circuit. '
                    'The driver had a fitted RISE motion profile. It did not use the recorded images. '
                    'These highly related laps are not independent validation examples.',
        training_inputs=['image', 'proprio'], requested_target='action', diagnostic_only=['applied'],
        schema=dict(image='uint8 [T+1,64,64,3] RGB', proprio='float32 [T+1,2] speed m/s, yaw rate rad/s',
                    action='float32 [T,2] requested steer, signed pedal (positive throttle, negative brake)',
                    applied='float32 [T,20,4] applied steer, throttle, brake, ignitionCut in tick order',
                    is_first='bool [T+1] reset observation', is_terminal='bool [T+1] finish observation'),
        alignment='Input at t produces action[t]. The next 20 native ticks use applied[t]. '
                  'The next observation is at t+1. T is the action count. No action is padded at finish.',
        episodes=episodes, **{key: sum(e[key] for e in episodes)
                              for key in ('transitions', 'observations', 'applied_ticks')})
    if fresh:
        report['audit_source'] = 'fresh_full_replay_and_video_check'
    (destination / 'manifest.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--fresh', action='store_true', help='Fully re-audit four new recordings')
    args = parser.parse_args()
    summary = prepare(args.root, args.destination, args.fresh)
    print(summary['transitions'], 'transitions from', len(summary['episodes']), 'verified drives')
