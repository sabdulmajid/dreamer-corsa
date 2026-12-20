"""Drive a frozen RISE motion policy in the unmodified research build."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
import numpy as np
from corsa_env import ROOT
from corsa_env.game import GameEnv
from corsa_env.game_lap import valid_native_lap
from corsa_env.transport import JsonProcess, node_binary
from corsa_learning.native_video import NativeCanvasRecorder

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def git(path,*args):
    return subprocess.check_output(['git','-C',str(path),*args], text=True).strip()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('model',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--steps',type=int,default=4000)
    ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--screen',action='store_true',help='Omit MP4. No lap claim.')
    args=ap.parse_args()
    app=ROOT/'vendor/librecorsa'
    if (git(app,'rev-parse','HEAD')!='910669354127b71c3905c8cae0d31aefb695532a'
            or git(app,'status','--porcelain')):
        raise ValueError('Expected the original pinned game bridge')
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    model=out/'model.json'
    model.write_bytes(args.model.read_bytes())
    env=GameEnv(seed=args.seed,max_steps=args.steps,mode='agent',initial_speed_mps=5.)
    actor=JsonProcess([node_binary(ROOT),'scripts/pace/readout.mjs',str(model.resolve())],ROOT)
    identity=actor.receive()
    if identity['sha256']!=sha(model):
        raise RuntimeError('Readout loaded a different model')
    meta=dict(controller='rise-motion-v1',inputs=['speed_mps','yaw_rate'],seed=args.seed,steps_limit=args.steps,
              checkpoint_sha256=sha(model),simulator=git(app,'rev-parse','HEAD'),project=git(ROOT,'rev-parse','HEAD'),
              dirty=bool(git(ROOT,'status','--porcelain')),training_circuit='rwanda_official_short',
              track_sha256=sha(app/'public/tracks/rwanda_official_short/track_data.json'),
              sources={p.name:sha(p) for p in sorted(Path(__file__).parent.glob('*')) if p.is_file()},
              action_hz=25,physics_hz=500,screen_only=args.screen)
    (out/'started.json').write_text(json.dumps(meta,indent=2)+'\n')
    video=None if args.screen else NativeCanvasRecorder(out)
    prev=[0.,0.]
    images=[]
    with (out/'drive.jsonl').open('w') as log:
        try:
            for i in range(args.steps+1):
                obs=env.step(dict(reset=i==0,action=np.asarray(prev,np.float32)))
                if video:
                    video.add(env.capture_native(),env.state,env.info,obs['image'])
                images.append(obs['image'])
                v,r=map(float,obs['proprio'])
                control=None if env.done else actor.request('act',speed=v,yaw=r)
                log.write(json.dumps(dict(state=env.state,info=env.info,output=control),allow_nan=False)+'\n')
                if i%200==0 or env.done:
                    log.flush()
                    print(i,round(env.info['route_progress_m']),round(3.6*v,2),env.info['off_track_time_s'],env.info['termination_reason'],flush=True)
                if env.done:
                    break
                prev=control['action']
        finally:
            actor.close()
            env.close()
            if video:
                video.close()
    np.savez_compressed(out/'camera.npz',image=np.stack(images))
    valid=valid_native_lap(env.info)
    outcome=dict(**meta,valid_lap=valid,simulation_seconds=env.state['sim_time'],steps=env.state['step_id'],
                 native_ms=env.info['native_last_lap_ms'],sectors_ms=env.info['native_sector_times_ms'],
                 contact_s=env.info['wall_contact_time_s'],departure_s=env.info['off_track_time_s'],
                 reason=env.info['termination_reason'],drive_sha256=sha(out/'drive.jsonl'),
                 camera_sha256=sha(out/'camera.npz'),video_sha256=sha(out/'native-canvas.mp4') if video else None)
    (out/'result.json').write_text(json.dumps(outcome,indent=2)+'\n')
    print(outcome['reason'],outcome['native_ms'],outcome['sectors_ms'],flush=True)

if __name__=='__main__':
    main()
