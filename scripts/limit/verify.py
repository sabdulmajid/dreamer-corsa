"""Verify the public v0.5 evidence and optional downloaded MP4s. Standard library, Python 3.11+."""
from pathlib import Path
import argparse
import json
import hashlib

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/'evidence/limit'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(name):
    return json.loads((DATA/(name+'.json')).read_bytes())


def check(ok, name):
    if not ok:
        raise ValueError(f'Inconsistent evidence for {name}')


def attempt(key, learner, plan, videos, folder=None):
    def get(name):
        if folder is None:
            return read(f'{key}/{name}')
        return json.loads((folder / (name + '.json')).read_bytes())
    audit, replay, result, compact = map(get, ('audit','policy-replay-audit','results','compact'))
    ep, = audit['episodes']
    run, = result['attempts']
    check(all(r['checkpoint_sha256']==learner['checkpoint_sha256'] for r in (audit,replay,result,compact))
          and learner['training_run_sha256']==audit['training_run_sha256']
          and plan['profiles'][key]==learner['settings']
          and learner['camera_updates']==plan['camera_updates']
          and learner['actor_updates']==plan['actor_updates'], key+' identity')
    inputs = {r['name']:r['sha256'] for r in replay['input_sha256']}
    check(len(replay['input_sha256'])==7 and inputs=={
        'evaluation.json':audit['evaluation_sha256'], 'run.json':audit['training_run_sha256'],
        'config.yaml':learner['config_sha256'], 'agent.pkl':learner['checkpoint_sha256'],
        **{f:ep['files_sha256'][f] for f in ('result.json','trajectory.npz','states.json')}
    }, key+' replay inputs')
    check(audit['trace_integrity_passed'] and audit['current_fidelity_verified']
          and audit['source_artifacts_verified'] and audit['source']==read('../distill/rise-audit')['source']
          and replay['exact_reproduction_passed'] and replay['all_recorded_outputs_exact']
          and result['teacher_enabled'] is False and result['training_writes'] is False
          and result['agent_speed_cap_mps'] is None and result['action_readout']==plan['output']
          and run['policy_seed']==plan['evaluation_seed'] and run['fixed_start']
          and run['vehicle']==plan['vehicle'] and run['track_id']==plan['track']
          and result['initial_speed_mps']==plan['initial_speed_mps']
          and run['steps']==ep['actions']==compact['steps']<=plan['max_actions']
          and ep['native_ticks']==run['steps']*20
          and run['steps']+1==ep['policy_rgb_hashes_verified']==ep['native_video_frames_verified']
          and compact['audit_sha256']==result['audit_sha256']==digest((folder or DATA/key)/'audit.json')
          and compact['native_video_sha256']==ep['native_video_sha256']
          and compact['clean_lap']==run['valid_lap']==ep['native_valid_lap']==audit['lap_claim_ready']
          and compact['terminated']==ep['termination_reason']==run['termination_reason'], key+' audit')
    videos['rise-'+key+'.mp4']=ep['native_video_sha256']
    if run['valid_lap']:
        profile=get('profile')
        check(profile['lap_ms']==sum(profile['sector_ms'])==ep['native_lap_ms']==compact['native_ms']
              ==run['native_lap_time_ms'] and run['off_track_time_s']==run['wall_contact_time_s']==0
              and run['native_sector_times_ms']==profile['sector_ms']==compact['sectors_ms']
              and profile['source_sha256']==ep['files_sha256']['states.json']
              and profile['maximum_sample_kmh']==compact['peak_timed_kmh'], key+' timing')
        return profile['lap_ms']
    check(compact['native_ms'] is None, key+' rejected lap')


def variants(name, prefix, identity, videos):
    report=read('../variants/'+name)
    check(report['frames']==report['verification']['checked_frames'] and len(report['sources'])==2, name)
    for i,src in enumerate(report['sources']):
        base='../variants/generated-'+prefix+'-'+str(i)
        audit=read(base+'-audit')
        reference=read(f'../variants/generated-reference-{i}')
        proof=read(f'../variants/generated-reference-{i}-audit')
        check(reference['teacher_enabled'] and not reference['learned_policy']
              and reference['reason']=='lap_complete' and reference['off_track_s']==reference['contact_s']==0
              and reference['ticks']==proof['transitions']*20 and proof['video_sha256']==reference['video_sha256']
              and proof['summary_sha256']==digest(DATA/f'../variants/generated-reference-{i}.json')
              and proof['track_id']==src['track_id']==audit['track_id']
              and src['parent_id']==proof['parent_id'] and proof['split']==audit['split']=='train', base+' data')
        check(src['audit_sha256']==digest(DATA/(base+'-audit.json'))
              and audit['checkpoint_sha256']==src['checkpoint_sha256']==identity
              and not audit['teacher_enabled'] and audit['zero_rewards'] and audit['replay_exact']
              and audit['replay_sha256']==digest(DATA/(base+'-replay.json'))
              and audit['protocol_sha256']==digest(DATA/(base+'-protocol.json'))
              and read(base+'-replay')['all_recorded_outputs_exact']
              and audit['termination_reason']==src['outcome']
              and src['source_frames']==audit['native_video_frames_verified']==audit['actions']+1, base+' actor')
        videos[f'arc{i}-reference.mp4']=proof['video_sha256']
    videos[name+'.mp4']=report['output_sha256']


def verify(folder=None):
    plan, training = read('plan'), read('training')
    check(training['plan_sha256']==digest(DATA/'plan.json') and
          training['adapted_world_sha256']==plan['world_checkpoint_sha256']==read('motion')['world_sha256']
          ==read('expanded')['world_sha256'] and set(plan['profiles'])==set(training['learners'])==set('abc')
          and all(digest(ROOT/f)==h for f,h in plan['training_files_sha256'].items()), 'training')
    videos={}
    times={k:attempt(k,v,plan,videos) for k,v in training['learners'].items()}
    data=read('expanded')
    world=read('adapt')
    check(not world['smoke'] and world['script_sha256']==digest(ROOT/'scripts/limit/adapt.py')
          and world['world_sha256']==training['adapted_world_sha256']
          and world['generated_train']==data['extra'] and data['extra']['parent_id']!=data['development']['parent_id']
          and world['excluded_recordings']['generated1']==data['development']['data_sha256']
          and world['excluded_recordings']['motion01']==data['rise_probe_sha256']
          and world['excluded_recordings']['pace_a']==read('a/audit')['episodes'][0]['files_sha256']['trajectory.npz']
          and world['excluded_recordings']['motion01'] not in world['rise_train']
          and data['extra_windows']==world['replaced']==46 and world['windows']==114
          and world['experiments']['mixed']['updates']==world['experiments']['rise']['updates']==152
          and world['experiments']['base']['updates']==0,'world comparison')
    for group in ('enc/','dec/','dyn/'):
        check(len({fit['parameters'][group] for fit in world['experiments'].values()})==3, group)
    best_ms, best=min((t,k) for k,t in times.items() if t is not None)
    winner=training['learners'][best]['checkpoint_sha256']
    student=read('../distill/training-check')['checkpoint_sha256']
    lap,=read(best+'/audit')['episodes']
    splits=read('splits')
    check(splits['lap_ms']==best_ms and splits['checkpoint_sha256']==winner
          and splits['states_sha256']==lap['files_sha256']['states.json']
          and sum(r['vs_board_ms'] for r in splits['markers'][1:])==best_ms-read('leader')['lap_ms']
          and sum(r['vs_v4_ms'] for r in splits['markers'][1:])==best_ms-plan['reference_student_ms'], 'splits')
    fastest, pair, forecasts=map(read, ('fastest','compare','futures'))
    full,=fastest['sources']
    old, new=pair['sources']
    check(old['checkpoint_sha256']==student and old['input_video_sha256']==read('../distill/rise-audit')[
          'episodes'][0]['native_video_sha256'] and new['checkpoint_sha256']==full['checkpoint_sha256']
          ==forecasts['checkpoint_sha256']==winner and full['input_video_sha256']==new['input_video_sha256']
          ==forecasts['source_sha256']==lap['native_video_sha256'] and fastest['frames']==lap['actions']+1
          and new['input_log_sha256']==full['input_log_sha256']==splits['states_sha256'], 'footage')
    for title,report in [('fastest',fastest),('compare',pair)]:
        check(read(title+'-verify')['checked_frames']==report['frames'], title)
        videos[title+'.mp4']=report['output_sha256']
    videos['futures.mp4']=forecasts['video_sha256']
    variants('generated','student',student,videos)
    variants('generated-a','pace-a',training['learners']['a']['checkpoint_sha256'],videos)
    corner=read('corner')
    check(corner['frames']==corner['verification']['checked_frames']
          and set(corner['runs'])==set('ABC'), 'corner comparison')
    for name,trial in corner['runs'].items():
        k=name.lower()
        check(trial['audit_sha256']==digest(DATA/k/'audit.json')
              and trial['video_sha256']==videos['rise-'+k+'.mp4']
              and trial['policy_replay_sha256']==digest(DATA/k/'policy-replay-audit.json')
              and trial['checkpoint_sha256']==training['learners'][k]['checkpoint_sha256'], 'corner '+k)
    videos['corner.mp4']=corner['output_sha256']
    extra, followup = read('d-training'), read('followup')
    check(extra['plan_sha256']==digest(DATA/'followup.json')
          and extra['frozen_digest']==training['frozen_digest']
          and extra['adapted_world_sha256']==training['adapted_world_sha256']
          and all(v==plan[k] for k,v in followup.items() if k not in ('selection','profiles')),
          'exploratory settings')
    d=extra['learners']['d']
    time_d=attempt('d',d,followup,videos)
    variants('generated-d','pace-d',d['checkpoint_sha256'],videos)
    if time_d is not None:
        dlap,=read('d/audit')['episodes']
        ds=read('d/splits')
        film=read('d/pace-d')
        driver,=film['sources']
        check(ds['lap_ms']==time_d and ds['states_sha256']==dlap['files_sha256']['states.json']
              ==driver['input_log_sha256'] and driver['input_video_sha256']==videos['rise-d.mp4']
              and ds['checkpoint_sha256']==d['checkpoint_sha256']==driver['checkpoint_sha256']
              and film['frames']==read('d/verify')['checked_frames']==dlap['actions']+1
              and sum(r['vs_board_ms'] for r in ds['markers'][1:])==time_d-read('leader')['lap_ms'],
              'exploratory recording')
        videos['pace-d.mp4']=film['output_sha256']
        reel=read('d/futures-d')
        check(reel['checkpoint_sha256']==d['checkpoint_sha256']
              and reel['source_sha256']==videos['rise-d.mp4']
              and reel['available']==reel['requested']==6, 'D forecast')
        videos['futures-d.mp4']=reel['video_sha256']
    local, replay, probe, feedback=(read('local/'+f) for f in ('local','replay','probe','feedback'))
    inputs={item['name']:item['sha256'] for item in replay['input_sha256']}
    check(local['replay_sha256']==digest(DATA/'local/replay.json') and local['policy_seed']==2
          and local['platform']=='cpu' and replay['exact_reproduction_passed'] and local['native_valid_lap']
          and local['actions']==probe['all_decisions']==feedback['responses']['count']
          and all(r['checkpoint_sha256']==training['learners']['a']['checkpoint_sha256']
                  for r in (local,replay,probe,feedback))
          and probe['trajectory_sha256']==inputs['trajectory.npz']==feedback['trajectory_sha256']
          and max(feedback['maximum_absolute_error_steer_and_pedal'])<=.0001
          and max(probe['batched_cpu_reconstruction']['max_absolute'])<=.0001, 'local run')
    manifest=read('videos')['files']
    check(videos=={k:v['sha256'] for k,v in manifest.items()}, 'release files')
    if folder:
        for name,h in videos.items():
            check((folder/name).stat().st_size==manifest[name]['bytes'] and digest(folder/name)==h, name)
    print('Valid times in ms',times,'Primary winner',best.upper(),best_ms,'Exploratory D',time_d,
          'Video records',len(videos),'Files verified',len(videos) if folder else 0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path,nargs='?',help='Directory with downloaded MP4 files')
    verify(p.parse_args().folder)
