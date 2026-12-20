"""Show two audited development drives on different generated training circuits."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from scripts.variants.drivers import PACES, checked_driver, label
from scripts.distill.compare import Drive, chapter_frames, readings
from scripts.evidence.audit_game import read_json, require
from scripts.pace.overlay import (AMBER, BG, BLUE, FPS, LIME, MUTE, RULE, TEXT,
    clock, compose, decode, digest, encode, inputs, text, verify)


def load(folder,pace=None):
    record=read_json(folder/'protocol.json')
    proof=read_json(folder/'audit.json')
    replay=read_json(folder/'replay.json')
    checked_driver(record['checkpoint'],pace)
    require(record.get('pace')==proof.get('pace')==pace, 'Wrong pace profile')
    video=folder/'native-canvas.mp4'
    require(proof['native_video_sha256']==digest(video)
            and proof['state_log_sha256']==digest(folder/'states.jsonl')
            and proof['protocol_sha256']==digest(folder/'protocol.json')
            and proof['replay_sha256']==digest(folder/'replay.json')
            and proof['raw_trajectory_sha256']==digest(folder/'trajectory.npz'),
            'A recording changed after verification')
    require(proof['replay_exact'] and replay['all_recorded_outputs_exact']
            and record['teacher_blocked'] and not proof['teacher_enabled']
            and record['mode']=='drive' and record['manifest']['split']=='train'
            and proof['checkpoint_sha256']==record['checkpoint']['checkpoint_sha256']
            and proof['track_id']==record['track_id'], 'Wrong model or controller')
    with (folder/'states.jsonl').open() as f:
        rows=tuple(readings(json.loads(line) for line in f))
    require(len(rows)==proof['native_video_frames_verified']==proof['actions']+1,'Timing mismatch')
    geometry=record['manifest']
    name=f"Seed {geometry['seed']}"+("   /   mirrored" if geometry['mirror'] else "")
    return Drive(video,rows,dict(name=name,track_id=proof['track_id'],parent_id=geometry['parent_id'],
        checkpoint_sha256=proof['checkpoint_sha256'],track_length_m=proof['track_length_m'],
        native_video_sha256=proof['native_video_sha256'],audit_sha256=digest(folder/'audit.json'),
        outcome=proof['termination_reason'],source_frames=len(rows),timed_pct=proof['timed_pct']))


def panel(pair,i,pace=None):
    pic=Image.new('RGB',(1280,360),BG)
    d=ImageDraw.Draw(pic)
    text(d,24,28,'DreamerV3   /   Generated circuits',25)
    text(d,1256,28,'LibreCorsa   /   LC26     •     Development drives     •     1× sim time',19,MUTE,'rm')
    d.line((0,55,1279,55),RULE,2)
    for x,drive,color in zip((0,640),pair,(BLUE,LIME),strict=True):
        end=len(drive.frames)-1
        f=drive.frames[min(i,end)]
        status='Driving' if i<end else 'Stopped · '+drive.evidence['outcome'].replace('_',' ')
        text(d,x+24,83,drive.evidence['name'],26,color,limit=315)
        text(d,x+616,83,status,21,AMBER if i>=end else TEXT,'rm',limit=270)
        d.rectangle((x,112,x+639,115),fill=color)
        text(d,x+24,161,f'{f.speed:.1f}',48)
        text(d,x+230,166,'km/h',22,MUTE,'rm')
        text(d,x+24,207,f'Peak   {f.peak:.1f} km/h',21,MUTE)
        inputs(d,x+278,150,f)
        d.line((x+24,246,x+616,246),RULE,2)
        text(d,x+24,278,'Elapsed',18,MUTE)
        text(d,x+113,278,clock(f.ms),24)
        text(d,x+282,278,'On-road progress',18,MUTE)
        text(d,x+616,278,f'{f.progress:,.1f} m',25,color,'rm')
    for y,bottom in ((56,111),(116,306)):
        d.line((640,y,640,bottom),RULE,2)
    d.line((0,307,1279,307),RULE,2)
    checkpoint=pair[0].evidence['checkpoint_sha256'][:10]
    driver='Fixed student' if pace is None else label(pace)
    if pace=='d':
        driver+=' (exploratory)'
    text(d,24,333,driver+'   /   '+checkpoint+'   /   No teacher',18,MUTE,limit=560)
    text(d,1256,333,'Time and progress start at reset. Stopped views hold the final frame.',18,TEXT,'rm')
    return pic


def render(pair,pace=None):
    streams=[decode(d,0,len(d.frames)) for d in pair]
    cameras=[None,None]
    for i in range(chapter_frames(pair)):
        for j,d in enumerate(pair):
            if i < len(d.frames):
                cameras[j]=next(streams[j]).reformat(width=640,height=360)
        yield compose(cameras,panel(pair,i,pace),116)


def compare(left,right,video,pace=None):
    pair=load(left,pace),load(right,pace)
    a,b=[d.evidence for d in pair]
    require(a['parent_id']!=b['parent_id'] and a['checkpoint_sha256']==b['checkpoint_sha256'],
            'Expected the same student on two distinct parents')
    json_file=video.with_suffix('.json')
    if video.exists() or json_file.exists() or video.suffix!='.mp4':
        raise ValueError('Expected a new MP4 output')
    count=chapter_frames(pair)
    encode(video,render(pair,pace))
    report=dict(output_sha256=digest(video),fps=FPS,frames=count,duration_s=count/FPS,
                scope=f'Exposed training circuits. Development only. Frozen {label(pace)}.',
                timing='1x from reset including approach. Hold the last frame until the longer run plus 2 seconds.',
                controls='Last applied native tick before the displayed observation. Neutral at reset.',
                sources=[dict(**d.evidence,held_frames=count-len(d.frames)) for d in pair],
                verification=verify(video,render(pair,pace),count,comparison=True))
    if pace is not None:
        report['pace']=pace
    if pace=='d':
        report['scope']+=' Exploratory follow-up.'
    json_file.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report['output_sha256'],count)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('left','right','video'):
        p.add_argument(key,type=Path)
    p.add_argument('--pace', choices=PACES, help='Select a frozen v0.5 actor. Default is the v0.4 student.')
    a=p.parse_args()
    compare(a.left,a.right,a.video,a.pace)
