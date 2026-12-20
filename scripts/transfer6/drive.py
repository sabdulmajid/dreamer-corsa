"""Run two frozen visual drivers on disjoint generated LibreCorsa circuits."""
import argparse
from base64 import b64decode
import hashlib
import json
from pathlib import Path
import subprocess

import av
import numpy as np

from corsa_env import ROOT
from corsa_learning.audit_policy import replay_attempt, comparison_mode
from corsa_learning.transfer import digest, identity, read
from scripts.distill.audit_transfer import measure
from scripts.evidence.audit_game import audit_records, require
from scripts.transfer6.camera import apply_calibration
from scripts.transfer6.fit import DATA
from scripts.variants.development import observation, policy_for, save, save_check
from scripts.variants.drivers import checked_driver
from scripts.variants.generate import layout, signature

# Choose only the seed and mirror in advance. Never construct test layouts while fitting.
TEST = {9:False, 19:True}
DRIVERS = ('d','calibrated')
SOURCES = (
    'evidence/transfer/plan.json',
    'scripts/transfer6/camera.py', 'scripts/transfer6/fit.py', 'scripts/transfer6/labels.ts',
    'scripts/transfer6/drive.py', 'scripts/transfer6/drive.mjs',
    'scripts/variants/generate.py', 'scripts/variants/session.ts', 'scripts/variants/development.py',
    'scripts/variants/archive.py', 'python/corsa_learning/transfer.py', 'python/corsa_learning/common.py',
    'scripts/variants/drivers.py', 'scripts/variants/track.mjs',
    'python/corsa_learning/policy.py', 'python/corsa_learning/visual_actor.py',
    'python/corsa_learning/audit_policy.py', 'scripts/evidence/audit_game.py',
    'scripts/distill/audit_transfer.py', 'tools/tracks/generate.py',
)


def protocol(learner, calibration):
    return dict(test=[dict(seed=k, mirror=v, variant=0) for k,v in TEST.items()],
        train_data_sha256=read(calibration).get('training',{}), source_sha256={name:digest(ROOT/name) for name in SOURCES},
        checkpoint=checked_driver(identity(learner),'d'), calibration_sha256=digest(calibration),
        drivers=list(DRIVERS), attempts_per_pair=1, max_actions=6500, initial_speed_mps=5,
        policy_seed=1, environment_seed=1, action_readout='mean', reward=0,
        inputs=['64x64 RGB','speed_mps','yaw_rate','episode flags'],
        primary='Native lap_complete with no off-track or wall contact from reset.',
        secondary='On-road timed progress excluding approach. Compare lap times only for valid laps.',
        reporting='Report all four trials. No updates or test selection.')


def course_record(track, test):
    meta=read(track/'manifest.json')
    permitted=TEST if test else {0:False,1:True}
    require(meta['seed'] in permitted, 'Unregistered seed')
    spec=layout(meta['seed'], 0, permitted[meta['seed']])
    require(signature(spec)==signature(read(track/'source/layout.json')), 'Layout mismatch')
    require(meta['specification_sha256']==signature(spec)
            and meta['split']==spec['split']==('test' if test else 'train')
            and meta['family']==spec['family'] and meta['parent_id']==spec['parent_id']
            and meta['track_id']==track.name=='dc_arc_'+signature(spec)[:16]
            and meta['mirror']==spec['mirror'] and meta['variant']==0, 'Unregistered circuit')
    if test:
        parents=[layout(k)['parent_id'] for k in (0,1,*TEST)]
        require(len(set(parents))==4, 'Repeated parent')
    for file in ('track_data.json',track.name+'.glb'):
        require(digest(track/file)==meta['files'][file],'Altered track file')
    return meta


def load(learner, out, config, driver, checkpoint):
    agent,policy,runtime=policy_for(learner.resolve(),out.resolve(),checkpoint)
    if driver=='calibrated':
        apply_calibration(policy, read(config))
    with agent.n_actions.lock:
        agent.n_actions.value=0
    return agent, policy, runtime


def freeze_digest(freeze):
    # Match the bytes of the human-readable file written by save().
    return hashlib.sha256((json.dumps(freeze,indent=2)+'\n').encode()).hexdigest()


def claim(root, manifest, driver, freeze):
    # Reserve this driver and parent before any test observation can be used.
    path=root/'attempts'
    path.mkdir(exist_ok=True)
    save(path/(manifest['track_id']+'-'+driver+'.json'),dict(
        driver=driver,parent_id=manifest['parent_id'],frozen_protocol_sha256=freeze_digest(freeze)))


def run(args, manifest, freeze):
    out, mode = args.out,args.mode
    out.mkdir(parents=True,exist_ok=False)
    agent,policy,runtime=load(args.learner,out,args.calibration,args.driver,freeze['checkpoint'])
    carry=agent.init_policy(1)
    if mode=='test':
        claim(args.freeze.parent,manifest,args.driver,freeze)
    browser=[ROOT/'node_modules/node/bin/node',Path(__file__).with_suffix('.mjs'),args.track,mode]
    rows=[]
    count=0
    with subprocess.Popen(browser,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as game:
        launch=json.loads(game.stdout.readline())
        require(launch['teacher_blocked'] and launch['manifest']==manifest, 'Wrong session')
        save(out/'protocol.json',dict(**launch,mode=mode,driver=args.driver,policy_runtime=runtime,
                                       frozen_protocol_sha256=freeze_digest(freeze)))
        with (out/'states.jsonl').open('x') as log, (out/'canvas.h264').open('xb') as stream:
            while True:
                row=json.loads(game.stdout.readline())
                sensors=observation(row)
                info,state=row['info'],row['state']
                require(info['track_id']==args.track.name and info['mode']=='agent' and
                        not info['teacher_enabled'] and not info['ai_autopilot'], 'Wrong driver')
                for timestamp,packet in row['packets']:
                    require(timestamp==count*40000,'Missing or reordered native frame')
                    stream.write(b64decode(packet,validate=True))
                    count+=1
                log.write(json.dumps(dict(info=info,state=state,
                    rgb_sha256=hashlib.sha256(sensors['image'].tobytes()).hexdigest()),allow_nan=False)+'\n')
                log.flush()
                carry,actions,_=policy(carry,{k:v[None] for k,v in sensors.items()})
                action=actions['action'][0]
                rows.append({**sensors,'action':action})
                if sensors['is_last']:
                    break
                game.stdin.write((json.dumps(action.tolist(),allow_nan=False)+'\n').encode())
                game.stdin.flush()
        game.stdin.close()
        require(game.wait(timeout=40)==0,'Browser failed')
    np.savez_compressed(out/'trajectory.npz',**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    print('Recorded actions',len(rows)-1,info['termination_reason'],info['valid_progress_m'],flush=True)
    if mode!='pilot':
        require(count==len(rows), 'Missing encoded frames')
        subprocess.run(['ffmpeg','-loglevel','error','-r','25','-f','h264','-i',out/'canvas.h264',
                        '-c','copy','-movflags','+faststart',out/'native-canvas.mp4'],check=True)


def verify(args, manifest, freeze):
    out=args.out
    record=read(out/'protocol.json')
    require(record['mode']==args.mode and record['teacher_blocked'] and record['driver']==args.driver
            and record['manifest']==manifest and record['track_id']==args.track.name
            and record['frozen_protocol_sha256']==freeze_digest(freeze), 'Protocol differs')
    agent,policy,runtime=load(args.learner,out,args.calibration,args.driver,freeze['checkpoint'])
    comparison_mode('exact',record['policy_runtime'],runtime)
    entries=[json.loads(s) for s in (out/'states.jsonl').read_text().splitlines()]
    with np.load(out/'trajectory.npz',allow_pickle=False) as data:
        obs=dict(data)
    require(len(entries)==len(obs['image']) and np.all(obs['reward']==0)
            and np.flatnonzero(obs['is_first']).tolist()==[0]
            and np.flatnonzero(obs['is_last']).tolist()==[len(entries)-1], 'Bad episode or reward')
    for i,row in enumerate(entries):
        info,state=row['info'],row['state']
        require(info['track_id']==args.track.name and info['initial_speed_mps']==5 and info['seed']==1
                and info['max_steps']==(25 if args.mode=='smoke' else 6500)
                and np.array_equal(obs['proprio'][i],np.array([state['speed_mps'],state['yaw_rate']],np.float32))
                and row['rgb_sha256']==hashlib.sha256(obs['image'][i].tobytes()).hexdigest(),
                'Changed observation or reset')
    evidence=audit_records(entries,obs['action'])
    if args.mode!='pilot':
        video=out/'native-canvas.mp4'
        with av.open(str(video)) as movie:
            n=0
            for frame in movie.decode(video=0):
                require((frame.width, frame.height)==(1280,720) and
                        abs(frame.time-n*.04)<1e-5, 'Video timeline differs')
                n+=1
        require(n==len(entries),'Missing native frames')
        evidence.update(native_video_sha256=digest(video),native_video_frames_verified=n,
            source='DriveSession canvas encoded live via WebCodecs H.264 at 25 Hz')
    replay=replay_attempt(agent,policy,{'policy_action_counter_start':0},obs)
    require(replay['all_recorded_outputs_exact'] and identity(args.learner)==freeze['checkpoint'],
            'Policy replay differs')
    save_check(out/'replay.json',replay)
    result=dict(frozen_protocol_sha256=freeze_digest(freeze),split=manifest['split'], driver=args.driver, parent_id=manifest['parent_id'],
        checkpoint_sha256=freeze['checkpoint']['checkpoint_sha256'],teacher_enabled=False,
        zero_rewards=True,replay_exact=True,seed=1,action_readout='mean',
        raw_trajectory_sha256=digest(out/'trajectory.npz'),state_log_sha256=digest(out/'states.jsonl'),
        replay_sha256=digest(out/'replay.json'),protocol_sha256=digest(out/'protocol.json'),
        track_sha256=digest(args.track/'track_data.json'),**evidence,**measure(entries))
    save_check(out/'audit.json',result)
    print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['freeze','smoke','pilot','test'])
    for key in ('learner','calibration','freeze'):
        p.add_argument(key,type=Path)
    p.add_argument('--track', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--driver',choices=DRIVERS)
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    frozen=protocol(args.learner,args.calibration)
    if args.mode=='freeze':
        require(set(frozen['train_data_sha256'])==set(DATA),'Missing training sources')
        save(args.freeze,frozen)
        print('Freeze SHA-256',digest(args.freeze))
    else:
        if args.mode=='test':
            require(read(args.freeze)==frozen,'Freeze differs')
        if not (args.out and args.track and args.driver):
            p.error('Supply --out, --track and --driver')
        meta=course_record(args.track,args.mode=='test')
        if args.verify:
            verify(args,meta,frozen)
        else:
            run(args,meta,frozen)
