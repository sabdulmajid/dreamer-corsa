"""Verify and pack a complete original-game demonstration for training only."""
import argparse
from base64 import b64decode
from fractions import Fraction
import json
from pathlib import Path

import av
import numpy as np

from scripts.variants.generate import PIN, layout, signature, sha


def validate_source(track, record):
    meta = json.loads((track/'manifest.json').read_bytes())
    spec = layout(meta['seed'],meta['variant'],meta['mirror'])
    digest = signature(spec)
    if not (meta['librecorsa_commit']==record['librecorsa_commit']==PIN
            and meta['split']==record['split']==spec['split']=='train'
            and meta['parent_id']==spec['parent_id']==record['parent_id']
            and meta['specification_sha256']==digest
            and meta['track_id']==record['id']==track.name=='dc_arc_'+digest[:16]
            and record['length']==meta['game_length_m']
            and record['mesh_sha256']==sha(track/(track.name+'.glb'))
            and record['track_sha256']==sha(track/'track_data.json')):
        raise ValueError("Unregistered training track")
    if not (record['model'] and record['sky'] and record['quality']=='high'
            and record['camera']=='tv_pod' and record['vehicle']=='lc26'
            and record['controller']=='native_reference' and record['teacher_enabled']
            and record['learned_policy'] is False and record['tick']==0
            and record['reason']=='lap_complete' and record['valid_progress_m']>=record['length']
            and record['off_track_s']==record['contact_s']==0
            and record['ticks']==20*record['transitions'] and record['transitions']>0):
        raise ValueError("Expected a clean native reference lap")


def arrays(path, count):
    image = np.empty((count+1,64,64,3),np.uint8)
    motion = np.empty((count+1,2),np.float32)
    actions = np.empty((count,2),np.float32)
    with path.open() as stream:
        for i in range(count+1):
            item = json.loads(next(stream,'null'))
            if not item or item['tick']!=20*i:
                raise ValueError("Missing or misaligned camera sample")
            image[i] = np.frombuffer(b64decode(item['rgb'],validate=True),np.uint8).reshape(64,64,3)
            motion[i] = [item['speed_mps'],item['yaw_rad_s']]
            if i<count:
                action = np.asarray(item['action'],dtype=np.float64)
                if action.shape!=(2,) or not np.isfinite(action).all() or np.abs(action).max()>1:
                    raise ValueError("Invalid steering or pedal")
                actions[i] = action
            elif item['action'] is not None:
                raise ValueError("Terminal observation has an action")
        if next(stream,None) is not None or not np.isfinite(motion).all():
            raise ValueError("Extra observations or invalid motion")
    return dict(image=image,proprio=motion,action=actions)


def archive(track, folder):
    record = json.loads((folder/'summary.json').read_bytes())
    validate_source(track,record)
    video,rows = folder/'reference.mp4',folder/'observations.jsonl'
    if record['video_sha256']!=sha(video) or record['observations_sha256']!=sha(rows):
        raise ValueError("Changed observations or video")
    n = record['transitions']
    data = arrays(rows,n)
    frames = 0
    with av.open(str(video)) as movie:
        for frame in movie.decode(video=0):
            if (frame.width,frame.height)!=(960,594) or frame.pts*frame.time_base!=Fraction(2*frames,25):
                raise ValueError("Unexpected frame shape or timestamp")
            frames+=1
    if frames!=record['video_frames'] or frames!=(n+1)//2:
        raise ValueError("Missing video frames")
    output = folder/'data.npz'
    with output.open('xb') as f:
        np.savez_compressed(f,**data)
    with np.load(output,allow_pickle=False) as packed:
        if set(packed)!=set(data) or any(not np.array_equal(data[k],packed[k]) for k in packed):
            raise ValueError("Changed numerical data")
    audit = dict(track_id=record['id'],parent_id=record['parent_id'],split='train',
                 controller=record['controller'],learned_policy=False,video_frames=frames,
                 transitions=n,seconds=n*.04,teacher_enabled=True,data_sha256=sha(output),
                 summary_sha256=sha(folder/'summary.json'),video_sha256=sha(video),
                 shapes={k:v.shape for k,v in data.items()},
                 indexing="image[i], proprio[i] precede action[i]. Observation i+1 follows 20 ticks.",
                 units="RGB uint8. Speed m/s and yaw rad/s. Requested steering and signed pedal.")
    with (folder/'audit.json').open('x') as f:
        json.dump(audit,f,indent=2,allow_nan=False)
        f.write('\n')
    print(json.dumps(audit))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("track",type=Path)
    p.add_argument("capture",type=Path)
    args=p.parse_args()
    archive(args.track,args.capture)
