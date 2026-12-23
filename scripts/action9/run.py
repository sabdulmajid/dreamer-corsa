"""Measure changes in speed and yaw rate from paired LC26 and model branches.

Requires the original private recordings and verified v0.7/v0.8 model files.
The public scoring procedure in verify.py needs only the Python standard library.
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from corsa_learning.transfer import digest, read
from scripts.distill.fit_world import load_motion
from scripts.forecast8.response import estimates
from scripts.forecast8.run import restore
from scripts.limit.motion import SEEDS, rollout

HERE = Path(__file__).resolve().parent
PROOF = HERE.parents[1] / 'evidence'
PLAN = read(HERE / 'protocol.json')
UNITS = np.array([3.6, 1.0])


def frozen_models(args):
    motion = read(PROOF / 'limit/motion.json')
    response = read(PROOF / 'forecast8/response.json')
    if (digest(args.head) != motion['head_sha256'] or
            digest(args.revised) != response['readout_sha256'] or
            list(SEEDS) != PLAN['seeds'] or motion['training'] != response['fit_archives']):
        raise ValueError('Unexpected regressions or sampling seeds')
    training, inputs = load_motion(args.motion)
    del training
    predict, imagine, world = restore(args.world, args.out, inputs)
    if (world != motion['world_sha256'] or world != response['world_sha256'] or
            [x['sha256'] for x in inputs] != motion['training']):
        raise ValueError('Unexpected world or training inputs')
    with np.load(args.head, allow_pickle=False) as weights:
        motion_only, augmented = weights['action_motion'], weights['augmented']
    revised = np.load(args.revised, allow_pickle=False)

    def forecast(obs, prev, commands):
        result = estimates(obs, prev, commands, (predict, imagine, augmented, revised))
        baseline = rollout(motion_only, obs['proprio'], prev, commands)
        return dict(motion=baseline[None], augmented=result['motion'],
                    revised=result['response'], decoder=result['native'])
    return forecast


def measure(name, episode, branches, predict):
    audit = read(PROOF / PLAN['audits_under_evidence'][name] / 'audit.json')
    source = audit['episodes'][0]
    archive = episode / 'trajectory.npz'
    replay = read(branches / f'{name}.json')
    if (replay['name'] != name or len(replay['results']) != 24 or
            replay['digest'] != source['files_sha256']['states.json'] or
            digest(archive) != source['files_sha256']['trajectory.npz']):
        raise ValueError('Mismatched recording')
    n = source['actions']
    origins = (2*np.arange(8)+1)*n//16
    history = origins[:, None] + np.arange(1-PLAN['context_steps'], 1)
    future = origins[:, None] + np.arange(PLAN['future_steps'])
    if history.min() < 0 or future.max() >= n:
        raise ValueError('Not enough history or future commands')
    with np.load(archive, allow_pickle=False) as data:
        commands = data['action']
        motion = data['proprio']
        obs = dict(image=data['image'][history], proprio=motion[history])
    prev = np.zeros_like(commands[history])
    prev[:, 1:] = commands[history[:, :-1]]
    reference = commands[future]
    pulse = PLAN['pulse_steps']
    pairs, rejections = [], {}
    for row in replay['results']:
        exceeds = max(row['errorSpeed'], row['errorYaw']) > 1e-5
        if exceeds != (row.get('rejectedAt') is not None):
            raise ValueError('Invalid replay rejection')
        if exceeds:
            rejection = dict(decision=row['rejectedAt'], max_speed_error_mps=row['errorSpeed'],
                             max_yaw_error_rad_s=row['errorYaw'])
            if row['offset'] == 0:
                rejections[row['origin']] = rejection
            elif rejections.get(row['origin']) != rejection:
                raise ValueError('Alternative diverged from reference before intervention')
    accepted = [r for r in replay['results'] if r['origin'] not in rejections]
    for index, shift in enumerate([0, *PLAN['offsets']]):
        rows = replay['results'][index::3]
        proposed = reference.copy()
        pedal = reference[:, :pulse, 1].astype(np.float64)
        proposed[:, :pulse, 1] = np.clip(pedal + shift, -1, 1)
        for i, row in enumerate(rows):
            if (row['origin'] != origins[i] or row['offset'] != shift or
                    not 0 <= row['errorSpeed'] or not 0 <= row['errorYaw']):
                raise ValueError('Invalid replay')
            np.testing.assert_array_equal(proposed[i], row['commands'])
            if row['origin'] in rejections:
                continue
            valid = row['failure']['step']-1 if row['failure'] else len(future[i])
            if len(row['motion']) != valid:
                raise ValueError('Invalid continuation length')
            if index == 0 and valid:
                np.testing.assert_allclose(row['motion'], motion[future[i, :valid]+1],
                                           atol=1e-5, rtol=0)
        # Neither forecast receives future camera images, motion targets or simulator state.
        predictions = predict(obs, prev, proposed)
        if index == 0:
            base, controls = predictions, rows
            continue
        for i, (control, shifted) in enumerate(zip(controls, rows, strict=True)):
            rejected = rejections.get(int(origins[i]))
            length = 0 if rejected else min(len(control['motion']), len(shifted['motion']))
            actual = np.array(shifted['motion'][:length]) - np.array(control['motion'][:length])
            # Preserve all draws. Only publish differences, never camera frames or controls.
            effects = {key: ((pred[:, i, :length].astype(np.float64) - base[key][:, i, :length])
                             * UNITS).round(8).tolist() for key, pred in predictions.items()}
            pairs.append(dict(
                origin=int(origins[i]), offset=shift, rejection=rejected,
                control_failure=control['failure'],
                failure=shifted['failure'], pedal_delta=(proposed[i, :pulse, 1] - pedal[i]).tolist(),
                clipped=int(np.sum(np.abs(pedal[i]+shift) > 1)),
                physics=(actual.reshape(-1, 2)*UNITS).round(8).tolist(), **effects))
    return dict(seed=replay['seed'], files={k: source['files_sha256'][k] for k in
                ('states.json', 'trajectory.npz')}, pairs=pairs,
                max_speed_error_mps=max(r['errorSpeed'] for r in accepted),
                max_yaw_error_rad_s=max(r['errorYaw'] for r in accepted))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('episodes', 'branches', 'world', 'head', 'revised', 'motion', 'out'):
        parser.add_argument('--'+flag, type=Path, required=True)
    parser.add_argument('--pilot', action='store_true', help='Check the first drive only')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    inputs = read(args.episodes)
    predict = frozen_models(args)
    drives = {}
    for name in PLAN['audits_under_evidence']:
        drives[name] = measure(name, Path(inputs[name]), args.branches, predict)
        print('Measured', name, flush=True)
        if args.pilot:
            return
    payload = dict(protocol_sha256=digest(HERE / 'protocol.json'), drives=drives)
    raw = json.dumps(payload, separators=(',', ':'), allow_nan=False).encode()
    (args.out / 'pairs.json.gz').write_bytes(gzip.compress(raw, mtime=0))


if __name__ == '__main__':
    main()
