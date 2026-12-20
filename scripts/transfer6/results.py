"""Assemble the four audits or check the public record with standard Python."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT/'evidence/transfer'
COURSES = {9:'north-loop', 19:'south-loop'}
DRIVERS = {'d':'early-brake', 'calibrated':'road-edges'}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def first_bend(path):
    """Post-hoc illustration only. The scoring plan uses full-episode metrics."""
    speeds=[]
    with path.open() as stream:
        for line in stream:
            row=json.loads(line)
            info=row['info']
            if not info['native_out_lap'] and 120<=info['track_s_m']<160:
                speeds.append(row['state']['speed_mps']*3.6)
    return dict(metric='Post-hoc mean speed over camera samples from 120 m to under 160 m after the line',
                frames=len(speeds),mean_kmh=round(statistics.fmean(speeds),1))


def assemble(folder):
    runs=[]
    for seed,course in COURSES.items():
        for key,driver in DRIVERS.items():
            path=folder/str(seed)/key
            run=read(path/'protocol.json')
            proof=read(path/'audit.json')
            replay=read(path/'replay.json')
            claim=read(folder/'attempts'/f"{run['track_id']}-{key}.json")
            stem=f'{course}-{driver}'
            video=read(folder/(stem+'.json'))
            for field,name in [('native_video','native-canvas.mp4'), ('raw_trajectory','trajectory.npz'),
                               ('state_log','states.jsonl'), ('protocol','protocol.json'), ('replay','replay.json')]:
                check(proof[field+'_sha256']==sha(path/name),'Source changed after audit')
            check(video['relabel']['audit_sha256']==sha(path/'audit.json') and
                  run['frozen_protocol_sha256']==claim['frozen_protocol_sha256']==proof['frozen_protocol_sha256']
                  and claim['driver']==run['driver']==proof['driver']==key
                  and claim['parent_id']==proof['parent_id']==run['manifest']['parent_id']
                  and run['teacher_blocked'] and run['mode']=='test', 'Mismatch between attempt and recording')
            runs.append(dict(filename=stem+'.mp4',circuit=video['relabel']['name'],
                model=video['relabel']['driver'],seed=seed,bundle_sha256=run['bundle_sha256'],
                worker_sha256=run['worker_sha256'],manifest=run['manifest'],audit=proof,
                replay=replay,video=video,first_bend=first_bend(path/'states.jsonl')))
    return runs


def verify(runs, videos=None):
    freeze=read(PUBLIC/'freeze.json')
    plan=read(PUBLIC/'plan.json')
    for name,expected in freeze['source_sha256'].items():
        check(expected==sha(ROOT/name),f'Frozen source changed: {name}')
    check(freeze['checkpoint']['checkpoint_sha256']==plan['checkpoint_sha256'],'Checkpoint changed')
    expected={(seed,key) for seed in COURSES for key in DRIVERS}
    check(len(runs)==4 and {(r['seed'],r['audit']['driver']) for r in runs}==expected, 'Missing trial')
    parents={read(PUBLIC/(name+'-audit.json'))['parent_id'] for name in ('arc-park','switchback')}
    for course in plan['test']:
        pair=[r for r in runs if r['seed']==course['seed']]
        for key in ('bundle_sha256','worker_sha256','manifest'):
            check(pair[0][key]==pair[1][key],'The paired drivers used different game assets')
        meta=pair[0]['manifest']
        check(meta['family']=='arc8' and meta['parent_id'] not in parents and
              all(meta[k]==course[k] for k in ('seed','mirror','split','variant')), 'Wrong parent or split')
        parents.add(meta['parent_id'])
        for r in pair:
            a,m,v=r['audit'],r['manifest'],r['video']
            driver=DRIVERS[a['driver']]
            check(r['filename']==f"{COURSES[r['seed']]}-{driver}.mp4" and
                  r['circuit']==course['name'] and r['model']==driver.replace('-',' ').title(), 'Wrong title')
            check(a['frozen_protocol_sha256']==sha(PUBLIC/'freeze.json') and
                  a['checkpoint_sha256']==plan['checkpoint_sha256'] and
                  a['track_sha256']==m['files']['track_data.json'] and a['track_id']==m['track_id'] and
                  a['parent_id']==m['parent_id'] and a['track_length_m']==m['game_length_m'] and
                  a['split']=='test' and a['zero_rewards'] and not a['teacher_enabled'], 'Setup changed')
            count=a['actions']+1
            check(a['replay_exact'] and r['replay']['all_recorded_outputs_exact'] and
                  r['replay']['replayed_observations']==count and a['native_ticks']==20*a['actions']
                  and a['actions']<=freeze['max_actions'], 'Replay mismatch')
            check(a['native_valid_lap']==(a['termination_reason']=='lap_complete'), 'Invalid lap outcome')
            if a['native_valid_lap']:
                check(a['native_lap_ms']>0 and a['off_track_s']==a['contact_s']==0 and a['timed_pct']==100,
                      'Unclean lap')
            check(v['frames']==count==a['native_video_frames_verified']==v['relabel']['verification']['checked_frames']
                  and v['relabel']['original_sha256']==v['replay']['video_sha256']==a['native_video_sha256']
                  and v['replay']['source_sha256']==a['state_log_sha256'] and abs(v['duration_s']-count/25)<.002
                  and v['audio_hz']==48000 and v['channels']==2 and v['mono_rms_db']>-60
                  and max(v['replay']['max_speed_error_mps'],v['replay']['max_yaw_error_rad_s'])<1e-5,
                  'Video or engine replay mismatch')
            if videos:
                check(v['sha256']==sha(videos/r['filename']), 'Video file changed')
    check(len(parents)==4,'Expected four distinct parents')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assemble',type=Path,help='Build from local verified recordings')
    p.add_argument('--videos',type=Path,help='Also verify each downloaded MP4 hash')
    args=p.parse_args()
    output=PUBLIC/'results.json'
    runs=assemble(args.assemble) if args.assemble else read(output)
    verify(runs,args.videos)
    if args.assemble:
        with output.open('x') as stream:
            json.dump(runs,stream,indent=2,allow_nan=False)
            stream.write('\n')
    print('Verified four records and four distinct parent circuits.')
