"""Drive one game from reset. Keep the camera stream for independent command replay."""
import argparse
import gzip
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import portal

from corsa_env.game import GameEnv, GAME_TRACK
from corsa_learning.policy import executed_action_carry
from corsa_learning.portable import WEIGHTS_SHA256
from scripts.distill.audit_transfer import measure
from scripts.driver.run import GAME, GAME_REV, load_driver
from scripts.evidence.audit_game import audit_records, require, sha256
from scripts.robust10.drive import server
from .control import ARMS, command

TRACK = '3ca057f78bc6d5e0f217873cc8fa38e4809f932cc318c12097e7612571b9b79a'
BASE = 'gain-1.12'


def policy_args(args):
    return SimpleNamespace(driver=BASE, weights=args.weights.resolve(), seed=args.seed)


def identity(weights):
    require(sha256(weights) == WEIGHTS_SHA256, 'Driver weights changed')
    here = Path(__file__).parent
    return dict(weights_sha256=WEIGHTS_SHA256, game_commit=GAME_REV, track_sha256=TRACK,
                driver=BASE, source={p.name: sha256(p) for p in (here/'control.py', here/'drive.py')})


def decide(policy, carry, obs, last, arm):
    sensors = dict(obs, reward=np.float32(0))
    carry, proposed, _ = policy(carry, {k: v[None] for k, v in sensors.items()})
    raw = np.asarray(proposed['action'][0], np.float32)
    actual = command(arm, raw, last, sensors['proprio'])
    if not np.array_equal(raw, actual):
        carry = executed_action_carry(carry, actual[None])
    return carry, raw, actual


def trial(args):
    track = Path(os.environ.get('DC_TRACK_FILE', GAME / 'public/tracks' / GAME_TRACK / 'track_data.json'))
    require(sha256(track) == TRACK, 'Wrong track')
    info = identity(args.weights)
    limit = 100 if args.smoke else 6500
    out = args.out.resolve() / f'{args.seed}-{args.arm}'
    out.mkdir(parents=True, exist_ok=False)
    portal.setup(ipv6=False)
    records, actions, images = [], [], []
    last = None
    with server(out, args.url) as url:
        env = GameEnv(seed=1, max_steps=limit, game_url=url)
        try:
            policy, carry = load_driver(env, policy_args(args), out)
            for step in range(limit+1):
                obs = env.step(dict(reset=step==0, action=last if step else np.zeros(2, np.float32)))
                v = env.info
                require(v['track_id'] == GAME_TRACK and v['mode']=='agent' and v['seed']==1
                        and not v['teacher_enabled'] and not v['ai_autopilot']
                        and not v['teacher_recommendations_allowed'] and v['initial_speed_mps']==5
                        and v['max_steps']==limit, 'Game setup mismatch')
                if obs['is_last']:
                    raw = last = np.zeros(2, np.float32)
                else:
                    carry, raw, last = decide(policy, carry, obs, last, args.arm)
                actions.append(last)
                images.append(obs['image'].copy())
                records.append(dict(state=env.state, info=v, proposal=raw.tolist(), action=last.tolist()))
                if obs['is_last']:
                    break
                if not step % 500:
                    print(out.name, step, 'decisions', flush=True)
            else:
                raise ValueError('Game did not terminate')
        finally:
            env.close()
    proof = audit_records(records, np.stack(actions))
    trace, inputs = out / 'trace.jsonl.gz', out / 'inputs.npz'
    with gzip.open(trace, 'xt', compresslevel=2) as f:
        for r in records:
            f.write(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n')
    np.savez_compressed(inputs,image=np.stack(images))
    final = records[-1]['info']
    result = dict(**info, arm=args.arm, policy_seed=args.seed, environment_seed=1, smoke=args.smoke,
                  trace_sha256=sha256(trace), inputs_sha256=sha256(inputs),
                  renderer=final['fidelity']['webgl_renderer'], **proof, **measure(records))
    result['sector_ms'] = final['native_sector_times_ms'] if result['native_valid_lap'] else None
    if not result['native_valid_lap']:
        result['native_lap_ms'] = None
    require(identity(args.weights)==info, 'Weights or source changed during drive')
    temp = out / 'result.partial'
    temp.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    temp.rename(out / 'result.json')
    print(out.name, result['termination_reason'], result['timed_pct'], result['native_lap_ms'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--arm', choices=ARMS, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--url')
    p.add_argument('--smoke', action='store_true')
    trial(p.parse_args())
