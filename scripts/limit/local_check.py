"""Verify a second local run of Pace A. Keep the local and cluster records separate."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from scripts.evidence.audit_game import audit_frames, audit_records
from scripts.limit.verify import check, digest, read


def measure(evaluation, replay_path):
    replay=json.loads(replay_path.read_bytes())
    run=json.loads((evaluation/'evaluation.json').read_bytes())
    result,=run['evaluation']
    episode=evaluation/'episode-000'
    driver=read('training')['learners']['a']
    check(run['checkpoint_sha256']==replay['checkpoint_sha256']==driver['checkpoint_sha256']
          and replay['exact_reproduction_passed'] and replay['all_recorded_outputs_exact']
          and result['policy_seed']==2 and result['fixed_start'] and result['action_readout']=='mean'
          and run['backend']=='game' and not run['teacher_enabled'] and not run['training_writes']
          and result['track_id']=='rwanda_official_short'
          and result['final_info']['initial_speed_mps']==5 and result['final_info']['vehicle']=='lc26',
          'second local drive')
    proofs={r['name']:r['sha256'] for r in replay['input_sha256']}
    for name in ('trajectory.npz','result.json','states.json','evaluation.json'):
        folder=evaluation if name=='evaluation.json' else episode
        check(digest(folder/name)==proofs[name], name)
    states=json.loads((episode/'states.json').read_bytes())
    check(states[-1]['info']==result['final_info'], 'terminal observation')
    with np.load(episode/'trajectory.npz',allow_pickle=False) as data:
        trace=audit_records(states,data['action'])
        trace.update(audit_frames(episode,states,data['image']))
    check(trace['native_valid_lap']==result['valid_lap'] and trace['actions']==result['steps']
          and trace['native_video_frames_verified']==result['steps']+1,'timing')
    return dict(scope='Local launcher check. Different device and seed. No source archive verification. '
                'Excluded from the registered GPU comparison.', checkpoint_sha256=run['checkpoint_sha256'],
                policy_seed=result['policy_seed'], platform=run['policy_runtime']['policy_devices'][0]['platform'],
                off_track_s=result['final_info']['off_track_time_s'],
                wall_contact_s=result['final_info']['wall_contact_time_s'],
                valid_progress_from_reset_m=round(result['final_info']['valid_progress_m'],3),
                peak_from_reset_kmh=round(3.6*max(r['state']['speed_mps'] for r in states),2),
                replay_sha256=digest(replay_path), replay_exact=True, **trace)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('evaluation',type=Path)
    p.add_argument('replay',type=Path)
    a=p.parse_args()
    print(json.dumps(measure(a.evaluation,a.replay),indent=2,allow_nan=False))
