"""Frozen actor on exposed generated training parents. Never a held-out score."""
import argparse
from base64 import b64decode
import json
from pathlib import Path
import pickle
import subprocess
from types import SimpleNamespace

import elements
import numpy as np
import portal

from corsa_env import ROOT
from corsa_learning.audit_policy import (observation_spaces, load_adapter, replay_attempt,
                                          policy_runtime, comparison_mode)
from corsa_learning.common import agent_for, source_provenance
from corsa_learning.native_video import NativeCanvasRecorder
from corsa_learning.policy import PolicyReadout
from corsa_learning.transfer import digest, identity, read
from scripts.distill.audit_transfer import measure
from scripts.evidence.audit_game import audit_records, audit_frames, require

from scripts.variants.drivers import PACES, checked_driver

SCRIPTS = ('development.py','development.mjs','track.mjs','launch.mjs','session.ts','drivers.py')
# The v0.4 study used commit 0fc57ce. Its launcher had no driver selection.
V4_LAUNCHER = '29739e771f3d174c304f20b7fed1d20ac8866ccc5e673275f11370556abe16ff'


# Commit f17a444 recorded pace A with the first three profiles registered.
ABC_SCRIPTS = {
    'development.py':'ac7d40c6f2c604b50ef8ccb7e8bd0a5186f07ffc59f3aac251d5b2ed79f89ef6',
    'drivers.py':'aa32b1bd9ee449195d88e1c4c191d1c826b9833c31e1c91c57bd1cc2137ac28f',
}


def scripts():
    return {name:digest(Path(__file__).with_name(name)) for name in SCRIPTS}


def matched_source(record, pace):
    current=scripts()
    if record.get('pace')!=pace:
        return False
    if record['scripts']==current:
        return True
    if pace in (None,'a','b','c') and 'pace' in record:
        return record['scripts']=={**current,**ABC_SCRIPTS}
    if pace is not None or 'pace' in record:
        return False
    current.pop('drivers.py')
    current['development.py']=V4_LAUNCHER
    return record['scripts']==current


def policy_for(learner, out, checkpoint):
    require(identity(learner)==checkpoint, 'Different actor or training record')
    portal.setup(ipv6=False)
    config = elements.Config.load(learner/'config.yaml').update({
        'logdir':str(out.resolve().parent), 'seed':1, 'jax.prealloc':False,
        'jax.platform':'cpu', 'jax.compute_dtype':'float32'})
    shape = SimpleNamespace(obs_space=observation_spaces(),
        act_space={'action':elements.Space(np.float32,(2,),-1,1)})
    agent=agent_for(config,shape)
    with (learner/'ckpt'/checkpoint['checkpoint_id']/'agent.pkl').open('rb') as f:
        saved=pickle.load(f)
    agent.load(saved)
    training=read(learner/'run.json')
    settings=dict(action_readout='mean',visual_actor_variant=training['visual_actor_variant'])
    policy=PolicyReadout(agent,'mean',load_adapter(saved,training,settings))
    return agent,policy,policy_runtime(agent,config)


def observation(row):
    state=row['state']
    require(row['reward']==0, 'Nonzero reward')
    image=np.frombuffer(b64decode(row['image']['rgb_base64'],validate=True),np.uint8).reshape(64,64,3)
    return dict(image=image,proprio=np.array([state['speed_mps'],state['yaw_rate']],np.float32),
                reward=np.float32(0),is_first=np.bool_(state['step_id']==0),
                is_last=np.bool_(row['terminated'] or row['truncated']),is_terminal=np.bool_(row['terminated']))


def save(path, data):
    with path.open('x') as f:
        json.dump(data,f,allow_nan=False,indent=2)
        f.write('\n')


def run(learner, track, out, mode, pace=None):
    checkpoint=checked_driver(identity(learner),pace)
    out.mkdir(parents=True,exist_ok=False)
    agent,policy,runtime=policy_for(learner,out,checkpoint)
    with agent.n_actions.lock:
        agent.n_actions.value=0
    carry=agent.init_policy(1)
    browser=[ROOT/'node_modules/node/bin/node',Path(__file__).with_suffix('.mjs'),track,mode]
    frames=NativeCanvasRecorder(out)
    rows=[]
    try:
        with subprocess.Popen(browser,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as game:
            launch=json.loads(game.stdout.readline())
            require(launch['teacher_blocked'] and launch['manifest']==read(track/'manifest.json')
                    and launch['manifest']['split']=='train', 'Unexpected circuit')
            save(out/'protocol.json',dict(**launch, checkpoint=checkpoint, pace=pace, action_readout='mean',
                 evaluation_source=source_provenance(), seed=1, mode=mode, policy_runtime=runtime,
                 scripts=scripts()))
            with (out/'states.jsonl').open('x') as log:
                while True:
                    row=json.loads(game.stdout.readline())
                    sensors=observation(row)
                    info, state=row['info'],row['state']
                    require(info['track_id']==track.name and info['mode']=='agent' and
                            not info['teacher_enabled'] and not info['ai_autopilot'], 'Unexpected driver')
                    frames.add(b64decode(row['png'],validate=True),state,info,sensors['image'])
                    log.write(json.dumps(dict(info=info,state=state),allow_nan=False)+'\n')
                    log.flush()
                    if mode=='preflight':
                        require(state['tick']==0 and not len(rows),'Unexpected preflight actions')
                        print('No-action reset passed for',track.name,flush=True)
                        break
                    carry,actions,_=policy(carry,{k:v[None] for k,v in sensors.items()})
                    action=actions['action'][0]
                    rows.append({**sensors,'action':action})
                    if sensors['is_last']:
                        break
                    game.stdin.write((json.dumps(action.tolist(),allow_nan=False)+'\n').encode())
                    game.stdin.flush()
            game.stdin.close()
            require(game.wait(timeout=40)==0,'Browser failed')
    finally:
        frames.close()
    require(identity(learner)==checkpoint,'Actor changed')
    if rows:
        np.savez_compressed(out/'trajectory.npz',**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
        print('Recorded actions',len(rows)-1,info['termination_reason'],info['valid_progress_m'],flush=True)


def save_check(path, data):
    # A second verification must match the archived proof without replacing it.
    if path.exists():
        require(read(path)==data, 'Verification differs from '+path.name)
    else:
        save(path,data)


def verify(learner,track,out,pace=None):
    checkpoint=checked_driver(identity(learner),pace)
    record=read(out/'protocol.json')
    require(record['mode']=='drive' and record['teacher_blocked'] and record['checkpoint']==checkpoint
            and record['manifest']==read(track/'manifest.json') and record['manifest']['split']=='train'
            and record['track_id']==track.name and record['action_readout']=='mean' and record['seed']==1
            and matched_source(record,pace),
            'Wrong protocol or changed source')
    for file in ('track_data.json',track.name+'.glb'):
        require(digest(track/file)==record['manifest']['files'][file],'Altered track file')
    agent,policy,runtime=policy_for(learner,out,checkpoint)
    comparison_mode('exact',record['policy_runtime'],runtime)
    entries=[json.loads(s) for s in (out/'states.jsonl').read_text().splitlines()]
    with np.load(out/'trajectory.npz',allow_pickle=False) as data:
        obs=dict(data)
    require(len(entries)==len(obs['image']) and np.all(obs['reward']==0) and obs['is_first'][0]
            and obs['is_last'][-1] and not np.any(obs['is_last'][:-1]) and not np.any(obs['is_first'][1:]),
            'Bad episode boundaries or rewards')
    for i,row in enumerate(entries):
        info,state=row['info'],row['state']
        require(info['track_id']==track.name and info['initial_speed_mps']==5 and info['seed']==1
                and info['max_steps']==3000 and np.array_equal(obs['proprio'][i],
                    np.array([state['speed_mps'],state['yaw_rate']],np.float32)), 'Changed motion or reset')
    evidence=audit_records(entries,obs['action'])
    evidence.update(audit_frames(out,entries,obs['image']))
    replay=replay_attempt(agent,policy,{'policy_action_counter_start':0},obs)
    require(replay['all_recorded_outputs_exact'] and identity(learner)==checkpoint,'Policy replay differs')
    save_check(out/'replay.json',replay)
    result=dict(scope='exposed training geometry, development only',split='train',
        checkpoint_sha256=checkpoint['checkpoint_sha256'],teacher_enabled=False,zero_rewards=True,
        replay_exact=True,seed=1,action_readout='mean',raw_trajectory_sha256=digest(out/'trajectory.npz'),
        state_log_sha256=digest(out/'states.jsonl'),replay_sha256=digest(out/'replay.json'),
        protocol_sha256=digest(out/'protocol.json'),track_sha256=digest(track/'track_data.json'),
        **evidence,**measure(entries))
    if pace is not None:
        result['pace']=pace
    save_check(out/'audit.json',result)
    print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['preflight','drive','verify'])
    for key in ('learner','track','out'):
        p.add_argument(key,type=Path)
    p.add_argument('--pace', choices=PACES, help='Select a frozen v0.5 actor. Default is the v0.4 student.')
    args=p.parse_args()
    if args.mode=='verify':
        verify(args.learner.resolve(),args.track.resolve(),args.out.resolve(),args.pace)
    else:
        run(args.learner.resolve(),args.track.resolve(),args.out.resolve(),args.mode,args.pace)
