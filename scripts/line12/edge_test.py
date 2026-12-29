"""Single reserved comparison of fixed road edges and bounded camera corrections."""
import argparse
from contextlib import contextmanager
import gzip
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import portal

from scripts.evidence.audit_game import require, sha256
from . import fusion, roads


TEST = 120289
MODEL = '05479d0841cba658c037c2ffbf7ee4b633106184b1a2790ba64c3ca35dafd7c2'
ARMS = {'edges': 0., 'edges-line': .15}


def check_layout(track, seed):
    if seed == roads.PILOT:
        return roads.manifest(track, seed)
    spec = roads.layout(TEST)
    meta = json.loads((track/'manifest.json').read_bytes())
    require(meta['seed'] == seed == TEST and meta['variant'] == 0 and not meta['mirror']
            and meta['track_id'] == track.name == 'dc_arc_'+roads.signature(spec)[:16]
            and meta['specification_sha256'] == roads.signature(spec)
            and meta['parent_id'] == spec['parent_id'] and meta['split'] == 'test'
            and meta['librecorsa_commit'] == roads.GAME_REV, 'Unexpected layout')
    for key, digest in meta['files'].items():
        require(sha256(track/key) == digest, 'Asset mismatch')
    return meta


@contextmanager
def experiment():
    """Supply only the driver factory and its identity to the shared capture process."""
    original, source = roads.make_driver, roads.identity

    def make_driver(model, mix, out):
        policy, carry = original(None, None, out)
        fusion.install(policy, model, mix)
        return policy, carry

    def identity(model, mix):
        require(sha256(model) == MODEL and mix in ARMS.values(), 'Changed experiment')
        data = source(None, None)
        data.update(mix=mix, model_sha256=MODEL,
                    arm=next(k for k,v in ARMS.items() if v == mix),
                    policy_sha256=sha256(Path(__file__).with_name('policy.py')),
                    net_sha256=sha256(Path(__file__).with_name('net.py')),
                    fusion_sha256=sha256(fusion.__file__), experiment_sha256=sha256(__file__),
                    edges_sha256=sha256(roads.ROOT/'scripts/transfer6/camera.py'),
                    calibration_sha256=hashlib.sha256((json.dumps(
                        fusion.calibration(), indent=2)+'\n').encode()).hexdigest())
        return data

    with patch.object(roads, 'make_driver', make_driver), patch.object(roads, 'identity', identity):
        yield


def compare(base, meta, model):
    snapshots = []
    for arm, mix in ARMS.items():
        path = base/arm
        verified = json.loads((path/'verified.json').read_bytes())
        source = json.loads((path/'result.json').read_bytes())
        require(verified == dict(**source, replayed_actions=source['actions']), 'No complete replay')
        require(all(verified[k] == v for k,v in roads.identity(model, mix).items()), 'Wrong driver')
        for filename, key in [('trace.jsonl.gz','trace_sha256'),('inputs.npz','inputs_sha256'),
                              ('launch.json','launch_sha256')]:
            require(sha256(path/filename) == verified[key], 'Changed run data')
        with gzip.open(path/'trace.jsonl.gz', 'rt') as f:
            rows = list(map(json.loads, f))
        require(all(verified[k] == v for k,v in roads.score(rows, meta).items()), 'Score mismatch')
        with np.load(path/'inputs.npz', allow_pickle=False) as data:
            initial = data['image'][0]
        snapshots.append((verified, rows, initial))
    (a, x, first), (b, y, second) = snapshots
    require(a['launch_sha256'] == b['launch_sha256'] and x[0]['state'] == y[0]['state']
            and x[0]['info']['fidelity'] == y[0]['info']['fidelity'], 'Different starting conditions')
    error = abs(first.astype(int)-second.astype(int))
    delta = None
    if a['native_valid_lap'] and b['native_valid_lap']:
        delta = b['native_lap_ms'] - a['native_lap_ms']
    report = dict(original=a, candidate=b, candidate_minus_original_ms=delta,
                  initial_camera_mae=float(error.mean()), first_different_action=next(
                      (i for i,(r,s) in enumerate(zip(x[:-1],y[:-1])) if r['action']!=s['action']), None),
                  verified_commands=a['actions']+b['actions'])
    roads.save(base/'results.json', report)
    print(a['native_lap_ms'], b['native_lap_ms'], delta, report['verified_commands'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--pilot', action='store_true')
    p.add_argument('--verify', action='store_true')
    p.add_argument('--arm', choices=(*ARMS,'compare'), required=True)
    a = p.parse_args()
    roads.check_game()
    portal.setup(ipv6=False)
    seed = roads.PILOT if a.pilot else TEST
    track = a.input.resolve()/('dc_arc_'+roads.signature(roads.layout(seed))[:16])
    manifest = check_layout(track, seed)
    out = a.out/str(seed)
    with experiment():
        if a.arm == 'compare':
            require(not a.pilot and not a.verify, 'Compare only scored trials')
            compare(out, manifest, a.model)
        else:
            (roads.verify if a.verify else roads.trial)(
                out/a.arm, track, manifest, a.model, ARMS[a.arm])
