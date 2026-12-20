"""Validate locally trained camera and actor checkpoints for the RISE pace study."""
import argparse
import json
from pathlib import Path
import pickle

import numpy as np

from corsa_learning.behavior_clone import parameter_digest
from corsa_learning.transfer import digest, read
from corsa_learning.visual_actor import validate_adapter

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT/'evidence/limit'


def load(run):
    name=(run/'ckpt/latest').read_text().strip()
    path=run/'ckpt'/name/'agent.pkl'
    meta=read(run/'summary.json')
    if (meta['status']!='complete' or meta['checkpoint_sha256']!=digest(path)
            or not (path.parent/'done').is_file()):
        raise ValueError('Unexpected learner identity')
    with path.open('rb') as f:
        return meta, pickle.load(f)


def check(world,folder,followup=False,speed=False):
    path=STUDY/('followup.json' if followup else 'plan.json')
    if speed:
        path=ROOT/'evidence/speed/plan.json'
    plan=read(path)
    original=read(ROOT/'evidence/distill/training-check.json')
    wm, base=load(world)
    source=plan['training_files_sha256']
    if (wm['checkpoint_sha256']!=plan['world_checkpoint_sha256']
            or wm['data']!=original['world_training_data']
            or any(digest(ROOT/name)!=sha for name,sha in source.items())):
        raise ValueError('Wrong fitting source, teacher data or starting world model')
    report=dict(plan_sha256=digest(path), adapted_world_sha256=wm['checkpoint_sha256'],
        actor_source='Fit each visual actor separately from the same RISE-adapted world model.',
        data='Same four original RISE reference datasets and motion 02 through 04 for each fit.',
        frozen_digest=parameter_digest(base['params']), earlier_rl_updates=wm['updates'],
        motion_world_updates=wm['world_updates'], learners={})
    for k,settings in plan['profiles'].items():
        root=folder/k
        meta,saved=load(root/'actor')
        run=read(root/'actor/run.json')
        actor=run['training_source_segments'][-1]
        camera=read(root/'camera/camera.json')
        profile=camera['profile']
        values=dict(ceiling=profile['max_speed_mps'],fraction=camera['speed_fraction'],
            lateral=profile['lateral_accel_mps2'], braking=profile['brake_mps2'],
            acceleration=profile['acceleration_mps2'], reserve=profile['reserve_m'],
            lookahead=profile['lookahead_s'], bend_accel=actor['bend_accel_mps2'],
            throttle_gain=actor['throttle_gain'])
        camera_file=root/'camera/camera.npz'
        reused=plan.get('reuse_camera_sha256',{}).get(k)
        if reused is not None and reused!=camera['camera_sha256']:
            raise ValueError('Expected a fixed camera for '+k)
        adapter=saved['visual_adapter']
        validate_adapter(adapter,640)
        with np.load(camera_file,allow_pickle=False) as data:
            if not all(np.array_equal(value,data[name]) for name,value in adapter['camera'].items()):
                raise ValueError('Restored camera does not match training output')
        if not (values==settings and actor['camera']==camera and digest(camera_file)==camera['camera_sha256']
                and camera['training_script_sha256']==source['scripts/distill/fit_camera.py']
                and actor['training_script_sha256']==source['scripts/distill/fit_actor.py']
                and camera['training_track']==run['tracks']==plan['track']
                and camera['dataset_manifest_sha256']==original['reference_datasets']
                and camera['motion_sha256']==[r['sha256'] for r in wm['data']]
                and camera['seed']==actor['seed']==plan['training_seed']
                and actor['actor_updates']==plan['actor_updates']
                and camera['camera_updates']==plan['camera_updates']
                and meta['training_examples']==camera['images']==51641
                and actor['source_checkpoint_sha256']==wm['checkpoint_sha256']
                and parameter_digest(saved['params'])==report['frozen_digest']
                and parameter_digest(saved['params'],True)!=parameter_digest(base['params'],True)
                and saved['counters']==base['counters']):
            raise ValueError('Inconsistent training record '+k)
        report['learners'][k]=dict(checkpoint_sha256=meta['checkpoint_sha256'],
            camera_sha256=camera['camera_sha256'], training_run_sha256=digest(root/'actor/run.json'),
            config_sha256=digest(root/'actor/config.yaml'), training_source=run['source'],
            settings=values, target_percentiles_mps=camera['speed_percentiles_mps_0_25_50_75_100'],
            reference_and_teacher_examples=meta['training_examples'],
            direct_teacher_examples=meta['direct_teacher_examples'],
            camera_updates=camera['camera_updates'],actor_updates=actor['actor_updates'])
    if len(set(r['checkpoint_sha256'] for r in report['learners'].values()))!=len(plan['profiles']):
        raise ValueError('Repeated checkpoint')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('world',type=Path)
    p.add_argument('folder',type=Path)
    study=p.add_mutually_exclusive_group()
    study.add_argument('--followup',action='store_true',help='Verify exploratory pace D separately')
    study.add_argument('--speed',action='store_true',help='Verify Corner Exit and Sprint')
    a=p.parse_args()
    print(json.dumps(check(a.world,a.folder,a.followup,a.speed),indent=2,allow_nan=False))
