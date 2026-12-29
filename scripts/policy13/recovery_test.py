"""Test a fixed steering pulse on one straight. No lap or free-driving claim."""
import argparse
from contextlib import nullcontext
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import elements
import numpy as np
import portal
from corsa_env.game import GameEnv, GAME_TRACK
from corsa_learning.audit_policy import observation_spaces
from corsa_learning.policy import executed_action_carry
from scripts.evidence.audit_game import audit_records, require, sha256
from scripts.smooth11 import drive
from .run import recovery_driver


SEED, START, END, CHECK, LIMIT = 10, 166, 170, 220, 360
PULSE = -.09


def save(path, obj):
    with path.open('x') as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)


def decide(policy, carry, image, motion, step, start):
    obs = dict(image=image, proprio=motion, reward=np.float32(0),
               is_first=np.bool_(step==0), is_last=np.bool_(False), is_terminal=np.bool_(False))
    carry, action, _ = policy(carry, {k:x[None] for k,x in obs.items()})
    raw = np.asarray(action['action'][0], np.float32)
    require(raw.shape==(2,) and np.isfinite(raw).all() and abs(raw).max()<=1, 'Invalid action')
    sent = raw.copy()
    if start <= step < start+4:
        sent[0] = np.clip(float(raw[0])+PULSE, -1., 1.)
        carry = executed_action_carry(carry, sent[None])
    return carry, raw, sent


def score(rows, pilot):
    issued = np.asarray([r['action'] for r in rows], np.float32)
    verdict = audit_records(rows, issued)
    final = rows[-1]['info']
    limit, start = (25, 10) if pilot else (LIMIT, START)
    require(not verdict['native_valid_lap'] and not issued[-1].any(), 'Unexpected finish')
    verdict['native_lap_ms'] = None
    clean = []
    for i, row in enumerate(rows):
        r = row['info']
        require(r['initial_speed_mps']==5 and r['seed']==1 and r['max_steps']==limit
                and r['track_id']==GAME_TRACK and r['track_split']=='train'
                and r['fidelity']['webgl_renderer']==final['fidelity']['webgl_renderer'], 'Wrong setup')
        clean.append(r['lap_valid'] and not r['native_lap_invalid'] and not r['off_track_time_s']
                     and not r['wall_contact_time_s'] and r['first_failure_tick'] is None
                     and row['state']['speed_mps']>=0)
        if i<len(rows)-1:
            expected = np.asarray(row['proposal'], np.float32)
            if start<=i<start+4:
                expected[0] = np.clip(float(expected[0])+PULSE,-1,1)
            require(np.array_equal(expected,issued[i]), 'Unexpected override')
    verdict.update(pulse_start=start, pulse=PULSE, pulse_decisions=max(0,min(len(rows)-1-start,4)),
                   renderer=final['fidelity']['webgl_renderer'], clean_to_limit=all(clean)
                   and len(rows)==limit+1 and final['termination_reason']=='time_limit')
    if pilot:
        require(verdict['clean_to_limit'], 'Pilot incomplete')
        return verdict
    offsets = np.array([r['info']['lateral_offset_m'] for r in rows])
    speed = np.array([r['state']['speed_mps'] for r in rows])
    yaw = np.array([r['state']['yaw_rate'] for r in rows])
    inside = (abs(offsets)<=2.) & (abs(yaw)<=.30) & (speed>=55.)
    verdict.update(status='ended_early', samples={i:dict(offset_m=offsets[i],speed_mps=speed[i],
        yaw_rad_s=yaw[i],station_m=rows[i]['info']['track_s_m'])
        for i in [START, END, END+10, END+25, CHECK, LIMIT] if i<len(rows)})
    if len(rows)>CHECK:
        window=slice(START,CHECK+1)
        excursion=float(np.max(abs(offsets[window]-offsets[START])))
        settled=bool(np.all(inside[CHECK-9:CHECK+1]))
        left=bool(np.any(~inside[START+1:CHECK+1]))
        status=('fault' if not all(clean[:CHECK+1]) else 'outside_at_start' if not inside[START]
                else 'stable' if not left else 'not_settled' if not settled
                else 'small_excursion' if excursion<.5 else 'recovered')
        verdict.update(status=status,inside_at_start=bool(inside[START]),outside_after_pulse_start=left,
                       settled=settled, peak_change_m=excursion, peak_abs_offset_m=float(abs(offsets[window]).max()),
                       peak_abs_yaw_rad_s=float(abs(yaw[window]).max()))
    return verdict


def run(args):
    track=drive.GAME/'public/tracks'/GAME_TRACK/'track_data.json'
    require(sha256(track)==drive.TRACK, 'Track changed')
    metadata=dict(**drive.identity(args.weights), harness_sha256=sha256(Path(__file__)),
                  policy_seed=args.seed, environment_seed=1, pilot=args.pilot)
    out=args.out/('pilot' if args.pilot else 'candidate' if args.model else 'original')
    start,limit=(10,25) if args.pilot else (START,LIMIT)
    inputs,trace=out/'inputs.npz',out/'trace.jsonl.gz'
    if not args.verify:
        out.mkdir(exist_ok=False,parents=True)
        images,rows=[],[]
        with drive.server(out.resolve(), args.url) as url:
            env=GameEnv(seed=1,max_steps=limit,game_url=url)
            try:
                policy,carry=drive.load_driver(env,drive.policy_args(args),out)
                sent=np.zeros(2,np.float32)
                for i in range(limit+1):
                    obs=env.step(dict(reset=i==0,action=sent))
                    images.append(obs['image'].copy())
                    if obs['is_last']:
                        raw=sent=np.zeros(2,np.float32)
                    else:
                        carry,raw,sent=decide(policy,carry,obs['image'],obs['proprio'],i,start)
                    rows.append(dict(info=env.info, state=env.state, action=sent.tolist(),proposal=raw.tolist()))
                    if obs['is_last']:
                        break
                else:
                    raise ValueError('Game did not stop')
            finally:
                env.close()
        np.savez_compressed(inputs,image=np.stack(images))
        with gzip.open(trace,'xt',compresslevel=2) as f:
            for r in rows:
                f.write(json.dumps(r,allow_nan=False)+'\n')
    else:
        with np.load(inputs,allow_pickle=False) as z:
            images=z['image']
        with gzip.open(trace,'rt') as f:
            rows=list(map(json.loads,f))
        require(images.dtype==np.uint8 and images.shape==(len(rows),64,64,3), 'Camera recording')
        shape=SimpleNamespace(obs_space=observation_spaces(),
                              act_space={'action':elements.Space(np.float32,(2,),-1,1)})
        replay=out/'replay'
        replay.mkdir(exist_ok=True)
        policy,carry=drive.load_driver(shape,drive.policy_args(args),replay)
        for i,row in enumerate(rows[:-1]):
            s=row['state']
            motion=np.array([s['speed_mps'],s['yaw_rate']],np.float32)
            carry,raw,sent=decide(policy,carry,images[i],motion,i,start)
            require(np.array_equal(raw,row['proposal']) and np.array_equal(sent,row['action']),
                    f'Changed command {i}')
    result=dict(**metadata,trace_sha256=sha256(trace),inputs_sha256=sha256(inputs),
                gate=policy.stats() if args.model else None, **score(rows,args.pilot))
    if args.verify:
        require(json.loads(json.dumps(result))==json.loads((out/'result.json').read_bytes()),'Changed result')
        result['replayed_actions']=len(rows)-1
    save(out/('verified.json' if args.verify else 'result.json'),result)
    print(out.name, result.get('status'),result['clean_to_limit'],result.get('replayed_actions'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--weights',type=Path,default=Path('runs/weights/lc26-rise-v1.npz'))
    p.add_argument('--model',type=Path)
    p.add_argument('--mix',type=float)
    p.add_argument('--url')
    p.add_argument('--verify',action='store_true')
    p.add_argument('--pilot',action='store_true')
    p.set_defaults(seed=SEED)
    args=p.parse_args()
    require((args.model is None)==(args.mix is None) and not (args.model and args.pilot), 'Unexpected driver')
    portal.setup(ipv6=False)
    with recovery_driver(args.model,args.mix) if args.model else nullcontext():
        run(args)
