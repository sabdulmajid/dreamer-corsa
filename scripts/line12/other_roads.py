"""Build car-relative path labels from clean drives on the two existing TRAIN layouts."""
import argparse
import json
from pathlib import Path
import numpy as np
from .labels import check, digest, ahead
from scripts.distill.fit_camera import inverse_steer

# Pinned native audits also bind the recorded state and image archives.
PARENTS = ('dc_arc_b929ad63d39b0c50','dc_arc_fce3902a4cd7464d')
AUDITS = (
    ('matrix8/pace/park','f995e7a84691869dba38bea2f33a2feec319cdc1550e888f345533bd9a5b285b'),
    ('matrix8/pace/switch','a2cc6a3cad3e62f3f948d465b39180fec5e5afc76de4d9acfc7df16260e25785'),
    ('transfer6/trial-0','626f533b0683c7437036f7f12003a3ec5a10007c1c45380a1653923bdec1c504'),
    ('transfer6/trial-1','045b77426c9f36fc149ddb5bcda604afb1438e30e3af8c761721ddf99b466124'))


def load(folder, index, sha):
    path = folder/'audit.json'
    check(digest(path) == sha, 'Incorrect training audit')
    audit = json.loads(path.read_bytes())
    track = PARENTS[index%2]
    check(audit['split']=='train' and audit['track_id']==track and audit['native_valid_lap']
          and audit['replay_exact'] and not audit['teacher_enabled'], 'Invalid source')
    video, trace = folder/'trajectory.npz', folder/'states.jsonl'
    check(digest(video)==audit['raw_trajectory_sha256'] and
          digest(trace)==audit['state_log_sha256'], 'Changed recordings')
    with trace.open() as stream:
        rows = list(map(json.loads,stream))
    check(all(r['info']['track_id']==track and r['info'].get('track_split',audit['split'])=='train'
              and r['state']['tick']==20*i and not r['info']['teacher_enabled']
              for i,r in enumerate(rows)), 'Unexpected track or control')
    pos = np.array([r['state']['position'] for r in rows])
    quat = np.array([r['state']['quaternion'] for r in rows])
    timed = np.array([not r['info']['native_out_lap'] for r in rows[:-1]])
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(pos,axis=0),axis=1))]
    with np.load(video, allow_pickle=False) as v:
        crop = v['image'][:-1,12:36].copy()
        motion, action = v['proprio'], v['action'][:-1]
    check(len(crop)==audit['actions']==len(rows)-1 and
          np.array_equal(action,np.float32([r['state']['requested_action'] for r in rows[1:]])),
          'Incorrect timing')
    path = ahead(pos[:-1],quat[:-1],pos,motion[:,0],arc[:-1])
    return dict(crop=crop,proprio=motion[:-1],action=action,timed=timed,**path,
                speed=motion[:-1,0],bend=np.float32(100*inverse_steer(action,motion[:-1])),
                episode=np.full(len(crop),30+index,np.int8),lateral_offset=np.zeros(len(crop),np.float32))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    a = parser.parse_args()
    data = [load(a.root/p,i,h) for i,(p,h) in enumerate(AUDITS)]
    merged = {k:np.concatenate([x[k] for x in data]) for k in data[0]}
    check(all(np.isfinite(x).all() for x in merged.values()),'Corrupt labels')
    archive = a.out/'roads.npz'
    with archive.open('xb') as f:
        np.savez_compressed(f,**merged)
    meta = dict(sha256=digest(archive),code_sha256=digest(Path(__file__)),
                sources=AUDITS,tracks=PARENTS,examples=[len(d['crop']) for d in data])
    with archive.with_suffix('.json').open('x') as f:
        json.dump(meta,f,indent=2)
    print(meta)
