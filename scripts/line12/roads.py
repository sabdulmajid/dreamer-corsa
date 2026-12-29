"""Compare fixed camera policies on two fresh test parents. No road-specific inputs."""
import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import elements
import numpy as np
import portal

from corsa_learning.audit_policy import observation_spaces
from corsa_learning.portable import WEIGHTS_SHA256
from scripts.distill.audit_transfer import measure
from scripts.driver.roads import NODE, ROOT, WEIGHTS, check_game, chrome, observation, receive
from scripts.driver.run import GAME_REV, load_driver
from scripts.evidence.audit_game import audit_records, require, sha256
from scripts.smooth11.check import movement
from scripts.variants.generate import layout, signature

PILOT = 120261
TEST = (120269, 120279)
BRIDGE = ROOT/'scripts/transfer6/drive.mjs'


def manifest(path, seed):
    spec = layout(seed)
    info = json.loads((path/'manifest.json').read_bytes())
    require(seed in (PILOT, *TEST) and info['track_id'] == path.name == 'dc_arc_'+signature(spec)[:16]
            and info['parent_id'] == spec['parent_id'] and info['specification_sha256'] == signature(spec)
            and info['split'] == ('train' if seed == PILOT else 'test') and info['seed'] == seed
            and not info['mirror'] and info['variant'] == 0 and info['librecorsa_commit'] == GAME_REV,
            'Wrong circuit')
    for key, digest in info['files'].items():
        require(sha256(path/key) == digest, 'Changed asset')
    return info


def identity(model, mix):
    require(sha256(WEIGHTS) == WEIGHTS_SHA256, 'Unexpected base weights')
    require((not model and mix is None) or (model and mix is not None and np.isfinite(mix) and 0 < mix <= 1),
            'Candidate requires model and positive mix at most 1')
    return dict(driver='gain-1.12', policy_seed=1, environment_seed=1, weights_sha256=WEIGHTS_SHA256,
                bridge_sha256=sha256(BRIDGE), evaluator_sha256=sha256(Path(__file__)),
                model_sha256=sha256(model) if model else None, mix=mix,
                policy_sha256=sha256(Path(__file__).with_name('policy.py')) if model else None)


def make_driver(model, mix, out):
    env = SimpleNamespace(obs_space=observation_spaces(),
                          act_space={'action': elements.Space(np.float32, (2,), -1, 1)})
    policy, carry = load_driver(env, SimpleNamespace(driver='gain-1.12', seed=1, weights=WEIGHTS), out)
    if model:
        from .policy import install
        install(policy, model, mix)
    return policy, carry


def decide(policy, carry, image, motion, reset):
    """Allowlist policy inputs. No command is requested for the terminal observation."""
    obs = dict(image=image, proprio=motion, reward=np.float32(0), is_first=np.bool_(reset),
               is_last=np.bool_(False), is_terminal=np.bool_(False))
    carry, act, _ = policy(carry, {k: v[None] for k,v in obs.items()})
    u = np.asarray(act['action'][0], dtype=np.float32)
    require(u.shape == (2,) and np.isfinite(u).all() and (abs(u) <= 1).all(), 'Bad command')
    return carry, u


def score(rows, meta):
    limit = 25 if meta['seed'] == PILOT else 6500
    actions = np.array([r['action'] for r in rows], np.float32)
    require(not actions[-1].any(), 'Unexpected terminal action')
    for row in rows:
        info = row['info']
        require(info['track_id'] == meta['track_id'] and info['max_steps'] == limit
                and info['initial_speed_mps'] == 5 and info['seed'] == 1, 'Wrong settings')
    result = {**audit_records(rows, actions), **measure(rows)}
    if result['native_valid_lap']:
        end = rows[-1]['info']
        finish = end['native_physics_time_ms'] - end['native_current_lap_ms']
        start = finish - result['native_lap_ms']
        u = [[t['steer'], t['throttle']-t['brake']] for row in rows
             for t in row['info']['applied_controls_per_tick'] if start < 2*t['tick'] <= finish]
        require(len(u)*2 == result['native_lap_ms'], 'Incomplete control history')
        result['timed'] = movement(np.array(u))
    else:
        result['native_lap_ms'] = None
    return result


def save(path, data):
    with path.open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)


def trial(out, track, meta, model, mix):
    out.mkdir(parents=True, exist_ok=False)
    frozen = identity(model, mix)
    save(out/'frozen.json', frozen)
    policy, carry = make_driver(model, mix, out)
    smoke = meta['seed'] == PILOT
    cmd = [NODE, BRIDGE, track, 'smoke' if smoke else 'test']
    rows, images = [], []
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          env=dict(os.environ, CORSA_CHROME_PATH=chrome())) as game:
        launch = receive(game)
        require(launch['teacher_blocked'] and launch['manifest'] == meta, 'Wrong session')
        save(out/'launch.json', launch)
        for i in range(26 if smoke else 6501):
            row = receive(game)
            obs = observation(row)
            images.append(obs['image'])
            if obs['is_last']:
                action = np.zeros(2, np.float32)
            else:
                carry, action = decide(policy, carry, obs['image'], obs['proprio'], i == 0)
            rows.append(dict(state=row['state'], info=row['info'], action=action.tolist()))
            if obs['is_last']:
                break
            game.stdin.write((json.dumps(action.tolist(), allow_nan=False)+'\n').encode())
            game.stdin.flush()
        else:
            raise ValueError('Game did not stop')
        game.stdin.close()
        require(game.wait(timeout=40) == 0, 'Browser session failed')
    trace, inputs = out/'trace.jsonl.gz', out/'inputs.npz'
    with gzip.open(trace, 'xt', compresslevel=2) as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False, separators=(',', ':'))+'\n')
    np.savez_compressed(inputs, image=np.stack(images))
    require(identity(model, mix) == frozen, 'Model or code changed')
    save(out/'result.json', dict(**frozen, **score(rows, meta), layout_seed=meta['seed'],
        parent=meta['parent_id'], manifest_sha256=sha256(track/'manifest.json'),
        launch_sha256=sha256(out/'launch.json'), trace_sha256=sha256(trace), inputs_sha256=sha256(inputs)))


def verify(out, track, meta, model, mix):
    frozen = identity(model, mix)
    require(frozen == json.loads((out/'frozen.json').read_bytes()), 'Different driver')
    launch = json.loads((out/'launch.json').read_bytes())
    require(launch['manifest'] == meta and launch['teacher_blocked'], 'Wrong launch')
    trace, inputs = out/'trace.jsonl.gz', out/'inputs.npz'
    with gzip.open(trace, 'rt') as f:
        rows = list(map(json.loads, f))
    expected = dict(**frozen, **score(rows, meta), layout_seed=meta['seed'], parent=meta['parent_id'],
                    manifest_sha256=sha256(track/'manifest.json'), launch_sha256=sha256(out/'launch.json'),
                    trace_sha256=sha256(trace), inputs_sha256=sha256(inputs))
    require(expected == json.loads((out/'result.json').read_bytes()), 'Verdict mismatch')
    with np.load(inputs, allow_pickle=False) as data:
        image = data['image']
    require(image.dtype == np.uint8 and image.shape == (len(rows),64,64,3)
            and not np.array_equal(image[0],image[-1]), 'Wrong camera sequence')
    path = out/'replay'
    path.mkdir(exist_ok=True)
    policy, carry = make_driver(model, mix, path)
    for i, row in enumerate(rows[:-1]):
        state = row['state']
        motion = np.array([state['speed_mps'], state['yaw_rate']], np.float32)
        carry, action = decide(policy, carry, image[i], motion, i == 0)
        require(np.array_equal(row['action'], action), f'Command {i} mismatch')
    require(identity(model, mix) == frozen, 'Model or code changed')
    save(out/'verified.json', dict(**expected, replayed_actions=len(rows)-1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--seed', type=int, required=True, choices=(PILOT,*TEST))
    p.add_argument('--model', type=Path)
    p.add_argument('--mix', type=float)
    p.add_argument('--verify', action='store_true')
    a = p.parse_args()
    check_game()
    portal.setup(ipv6=False)
    track = a.input.resolve()/('dc_arc_'+signature(layout(a.seed))[:16])
    out = a.out/str(a.seed)/('candidate' if a.model else 'baseline')
    (verify if a.verify else trial)(out, track, manifest(track, a.seed), a.model, a.mix)
