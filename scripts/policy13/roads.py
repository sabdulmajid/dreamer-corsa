"""Compare a frozen recovery policy against adaptive-fast on two fresh circuits."""
import argparse
from contextlib import contextmanager
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import portal

from scripts.evidence.audit_game import require, sha256
from scripts.line12 import roads


PILOT = 130261
TEST = (130269, 130279)


def identity(actor, mix):
    require(sha256(roads.WEIGHTS) == roads.WEIGHTS_SHA256, 'Wrong base model')
    require((actor is None and mix is None) or
            (actor is not None and mix is not None and 0 < mix <= 1), 'Wrong mix')
    files = ['scripts/line12/roads.py', 'scripts/driver/run.py', 'scripts/guidance8/camera.py',
             'scripts/transfer6/camera.py', 'scripts/policy13/roads.py']
    if actor:
        files += ['scripts/line12/net.py', 'scripts/line12/policy.py', 'scripts/policy13/policy.py']
    return dict(driver='recovery' if actor else 'adaptive-fast', policy_seed=1, environment_seed=1,
                weights_sha256=roads.WEIGHTS_SHA256, bridge_sha256=sha256(roads.BRIDGE),
                game_commit=roads.GAME_REV, actor_sha256=sha256(actor) if actor else None, mix=mix,
                source_sha256={k:sha256(roads.ROOT/k) for k in files})


@contextmanager
def comparison():
    """Use the previous recording and re-inference protocol with only a new driver factory."""
    drivers = []

    def factory(actor, mix, out):
        env = SimpleNamespace(obs_space=roads.observation_spaces(), act_space={
            'action': roads.elements.Space(np.float32, (2,), -1, 1)})
        driver = 'gain-1.12' if actor else 'adaptive-fast'
        policy, carry = roads.load_driver(env, SimpleNamespace(driver=driver, seed=1,
                                                               weights=roads.WEIGHTS), out)
        if actor:
            from .policy import install
            policy = install(policy, actor, mix)
        drivers.append(policy)
        return policy, carry

    with patch.multiple(roads, PILOT=PILOT, TEST=TEST, make_driver=factory, identity=identity):
        yield drivers


def run(base, track, meta, actor, mix, verify):
    out = base/('candidate' if actor else 'baseline')
    with comparison() as drivers:
        (roads.verify if verify else roads.trial)(out, track, meta, actor, mix)
    require(len(drivers) == 1, 'Unexpected number of policy starts')
    stats = drivers[0].stats()
    result = json.loads((out/'result.json').read_bytes())
    require(stats['camera_frames']+stats['edge_frames'] == result['actions'], 'Missing guidance choice')
    if verify:
        require(stats == json.loads((out/'guidance.json').read_bytes()), 'Different guidance choices')
        roads.save(out/'verified_guidance.json', stats)
    else:
        roads.save(out/'guidance.json', stats)


def verified(path, meta, actor, mix):
    data = json.loads((path/'verified.json').read_bytes())
    original = json.loads((path/'result.json').read_bytes())
    require(data == dict(**original, replayed_actions=original['actions']), 'Incomplete audit')
    require(all(data[k] == v for k, v in identity(actor, mix).items()), 'Unexpected model')
    for name, key in [('trace.jsonl.gz','trace_sha256'), ('inputs.npz','inputs_sha256'),
                      ('launch.json','launch_sha256')]:
        require(sha256(path/name) == data[key], 'Recording changed')
    with gzip.open(path/'trace.jsonl.gz','rt') as f:
        trace = list(map(json.loads, f))
    require(all(data[k] == v for k,v in roads.score(trace, meta).items()), 'Score changed')
    with np.load(path/'inputs.npz', allow_pickle=False) as archive:
        initial = archive['image'][0]
    require(sha256(path/'guidance.json') == sha256(path/'verified_guidance.json'), 'Different guidance')
    data['guidance'] = json.loads((path/'verified_guidance.json').read_bytes())
    return data, trace[0]['state'], initial


def compare(base, meta, actor, mix):
    require(meta['seed'] in TEST and actor is not None, 'Expected a scored test and frozen actor')
    a, s, x = verified(base/'baseline', meta, None, None)
    b, t, y = verified(base/'candidate', meta, actor, mix)
    require(a['launch_sha256'] == b['launch_sha256'] and s == t, 'Different reset conditions')
    require(a['parent'] == b['parent'] == meta['parent_id'], 'Different layouts')
    lap_delta = None
    if a['native_valid_lap'] and b['native_valid_lap']:
        lap_delta = b['native_lap_ms']-a['native_lap_ms']
    data = dict(original=a, candidate=b, candidate_minus_original_ms=lap_delta,
                initial_state_matched=True, initial_image_equal=bool(np.array_equal(x,y)),
                initial_image_mae=float(np.abs(x.astype(float)-y).mean()),
                replayed_actions=a['actions']+b['actions'])
    roads.save(base/'results.json', data)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--actor', type=Path)
    p.add_argument('--mix', type=float)
    p.add_argument('--seed', type=int, required=True, choices=(PILOT, *TEST))
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--verify', action='store_true')
    modes.add_argument('--compare', action='store_true')
    a = p.parse_args()
    roads.check_game()
    portal.setup(ipv6=False)
    identity(a.actor, a.mix)
    track = a.input.resolve()/('dc_arc_'+roads.signature(roads.layout(a.seed))[:16])
    with comparison():
        meta = roads.manifest(track, a.seed)
    base = a.out/str(a.seed)
    if a.compare:
        compare(base, meta, a.actor, a.mix)
    else:
        run(base, track, meta, a.actor, a.mix, a.verify)
