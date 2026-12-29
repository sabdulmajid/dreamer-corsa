"""Freeze the best development policy before disclosing the test results."""
import argparse
import json
from pathlib import Path
from scripts.evidence.audit_game import sha256, require, TRAIN_APP_COMMIT
from corsa_learning.portable import WEIGHTS_SHA256

HERE=Path(__file__).parent
ROOT=HERE.parents[1]


def read(path):
    return json.loads(path.read_bytes())


def validated(folder,actor,seed):
    data=read(folder/'result.json')
    check=read(folder/'verified.json')
    if actor is None:
        require(len(check)==1,'Expected one original drive')
        check=check[0]
    require(all(check[k]==v for k,v in data.items()),'Different verification results')
    require(data['current_fidelity_verified'] and not data['smoke'] and data['environment_seed']==1
            and data['policy_seed']==seed and data['driver']=='gain-1.12' and data['arm']=='stock'
            and data['track_id']=='rwanda_official_short' and data['track_length_m']==5340
            and data['game_commit']==TRAIN_APP_COMMIT and data['weights_sha256']==WEIGHTS_SHA256
            and 'RTX 3090' in data['renderer'],'Wrong game or configuration')
    require(sha256(folder/'trace.jsonl.gz')==data['trace_sha256']
            and sha256(folder/'inputs.npz')==data['inputs_sha256']
            and data['actions']==check['reproduced_actions']>0
            and data['native_ticks']==20*data['actions'],'Bad trace')
    worker=read(folder/'worker.json')
    require(worker['gpu_verified'] and not worker['pilot'] and worker['samples']>0,'Unverified renderer')
    require(all(sha256(folder/k)==v for k,v in worker['sha256'].items()),'Transfer mismatch')
    if data['native_valid_lap']:
        require(data['termination_reason']=='lap_complete' and not data['contact_s'] and not data['off_track_s']
                and sum(data['sector_ms'])==data['native_lap_ms']>0 and data['first_failure_tick'] is None,
                'Invalid finish')
    else:
        require(data['native_lap_ms'] is None and data['termination_reason']!='lap_complete','Failed run with time')
    if actor:
        require(data['camera']=='recovery_actor' and data['model_sha256']==sha256(actor)
                and data['source']['policy.py']==sha256(HERE/'policy.py')
                and data['source']['run.py']==sha256(HERE/'run.py'),'Actor mismatch')
        gate=read(folder/'guidance.json')
        require(gate['camera_frames']+gate['edge_frames']==data['actions'],'Missing guidance')
        check['guidance']=gate
    else:
        require('mix' not in data and 'model_sha256' not in data,'Wrong control')
    check['run_id']=worker['job_id']
    return check


def select(root,protocol,arm_names):
    model=root/'train/fit/actor.npz'
    fit=read(model.with_name('fit.json'))
    require(fit['platform']=='gpu' and fit['updates']==3600 and not fit['pilot'] and
            sha256(model)==fit['actor_sha256'] and all(sha256(HERE/k)==v for k,v in fit['code'].items()),
            'Expected full GPU fit')
    rows=[validated(root/'dev'/arm/'actor/9-stock',model,9) for arm in arm_names]
    require([r['mix'] for r in rows[:2]]==[1.,.4] and len({r['mix'] for r in rows})==len(rows)
            and len({r['renderer'] for r in rows})==1,'Different development conditions')
    best=min(rows,key=lambda r:(not r['native_valid_lap'],r['native_lap_ms'] or 0,
                                -r['on_road_timed_m'],-r['mix']))
    return dict(protocol_sha256=sha256(protocol),actor_sha256=sha256(model),
                mix=best['mix'],selection_seed=9,source=best['source'],
                selected_trace=best['trace_sha256'],development=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--protocol',type=Path,required=True)
    p.add_argument('--arms',nargs='+',default=['full','blend'])
    args=p.parse_args()
    result=select(args.root,args.protocol,args.arms)
    for r in result['development']:
        print(r['mix'],r['termination_reason'],r['on_road_timed_m'],r['native_lap_ms'])
    with args.out.open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print('Selected',result['mix'],result['actor_sha256'],sha256(args.out))
