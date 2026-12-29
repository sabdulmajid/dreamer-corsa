"""Independently check the saved controls and timing on the held-out layout."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scripts.distill.audit_transfer import measure
from scripts.evidence.audit_game import audit_records, require, sha256
from .check import movement
from .control import ARMS, command
from .transfer import TRACK, BASE, WEIGHTS, GAME_REV
from corsa_learning.portable import WEIGHTS_SHA256


def verify(folder, track, base, arm):
    meta = json.loads((track/'manifest.json').read_bytes())
    require(meta['track_id'] == track.name == TRACK and meta['seed'] == 85689
            and meta['split'] == 'test' and meta['librecorsa_commit'] == GAME_REV, 'Wrong track')
    for path, digest in meta['files'].items():
        require(sha256(track/path) == digest, 'Changed layout')
    row = json.loads((folder/'result.json').read_bytes())
    path = folder/'trace.jsonl.gz'
    require(row['trace_sha256'] == sha256(path) and row['driver'] == base and row['arm'] == arm
            and row['track_sha256'] == meta['files']['track_data.json']
            and row['weights_sha256'] == sha256(WEIGHTS) == WEIGHTS_SHA256, 'Changed run')
    with gzip.open(path, 'rt') as f:
        records = list(map(json.loads, f))
    actions = np.asarray([r['action'] for r in records], np.float32)
    proof = {**audit_records(records, actions), **measure(records)}
    prev = None
    for r, action in zip(records[:-1], actions[:-1], strict=True):
        info, state = r['info'], r['state']
        require(info['track_id'] == TRACK and info['seed'] == row['environment_seed'] == 1
                and info['initial_speed_mps'] == 5 and info['max_steps'] == 6500, 'Settings')
        motion = np.array([state['speed_mps'], state['yaw_rate']], np.float32)
        prev = command(arm, np.asarray(r['proposal'], np.float32), prev, motion)
        require(np.array_equal(prev, action), 'Filter differs')
    require(not actions[-1].any(), 'Unexpected terminal command')
    if proof['native_valid_lap']:
        info = records[-1]['info']
        finish = info['native_physics_time_ms'] - info['native_current_lap_ms']
        lap = proof['native_lap_ms']
        ticks = [t for r in records for t in r['info']['applied_controls_per_tick']
                 if finish-lap < t['tick']*2 <= finish]
        require(len(ticks)*2 == lap, 'Missing ticks')
        proof['timed'] = movement(np.array([[t['steer'], t['throttle']-t['brake']] for t in ticks]))
    else:
        proof['native_lap_ms'] = None
    require(all(row[k] == v for k,v in proof.items()), 'Different result')
    if base == 'adaptive-fast':
        cam = row['camera_selection']
        require(cam['camera_frames'] + cam['edge_frames'] == row['actions'], 'Camera count')
    return row


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', required=True, type=Path)
    p.add_argument('--track', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    results = []
    for base in (BASE, 'adaptive-fast'):
        for arm in ARMS:
            r = verify(a.folder/f'{base}-{arm}', a.track, base, arm)
            print(base, arm, r['native_lap_ms'], r['on_road_timed_m'],
                  r.get('timed',{}).get('mean_abs_100ms'), r.get('camera_selection'))
            results.append(r)
    with a.output.open('x') as f:
        json.dump(results, f, indent=2, allow_nan=False)
