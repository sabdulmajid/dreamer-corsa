"""Add telemetry bands to a complete, verified recording. Retain every frame."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from scripts.distill.compare import Drive, readings
from scripts.evidence.audit_game import read_json, require
from scripts.pace.overlay import (BG, BLUE, FPS, LIME, MUTE, RED, RULE, TEXT,
    clock, compose, decode, digest, encode, inputs, text, verify)
from scripts.showcase.mux import mux

ROADS = {0:'Arc Park',1:'Switchback',9:'North Loop',19:'South Loop'}
NAMES = {'d':'Early Brake','calibrated':'Road Edges'}


def load(folder):
    proof=read_json(folder/'audit.json')
    run=read_json(folder/'protocol.json')
    for key,name in [('native_video','native-canvas.mp4'),('state_log','states.jsonl'),
                     ('protocol','protocol.json'),('replay','replay.json')]:
        require(proof[key+'_sha256']==digest(folder/name),'Unverified recording')
    require(run['driver']==proof['driver'] and proof['replay_exact']
            and run['teacher_blocked'] and not proof['teacher_enabled']
            and run['track_id']==proof['track_id'] and run['mode'] in ('test','smoke'),
            'Unexpected controller or circuit')
    with (folder/'states.jsonl').open() as stream:
        rows=[json.loads(s) for s in stream]
    frames=tuple(readings(rows))
    require(len(frames)==proof['native_video_frames_verified']==proof['actions']+1,'Timing mismatch')
    proof.update(name=ROADS[run['manifest']['seed']],smoke=run['mode']=='smoke')
    return Drive(folder/'native-canvas.mp4',frames,proof),[r['info'] for r in rows]


def panel(proof, reading, info):
    pic=Image.new('RGB',(1280,212),BG)
    draw=ImageDraw.Draw(pic)
    color=LIME if proof['driver']=='calibrated' else BLUE
    for x in (20,32,44):
        draw.polygon([(x,56),(x+8,56),(x+21,20),(x+13,20)],color)
    text(draw,78,26,proof['name'],24)
    text(draw,78,52,'LibreCorsa   /   LC26',17,MUTE)
    text(draw,325,26,NAMES[proof['driver']]+'   /   DreamerV3',22,color)
    text(draw,325,52,'64 × 64 RGB   /   speed   /   yaw rate',17,MUTE,bold=False)
    text(draw,722,26,'Camera check' if proof['smoke'] else 'Unseen circuit',22)
    text(draw,722,52,'No teacher   /   1× sim time',17,MUTE)
    text(draw,1256,26,'Elapsed from reset',16,MUTE,'rm')
    text(draw,1256,53,clock(reading.ms),25,TEXT,'rm')
    for x in (297,696,1030):
        draw.line((x,16,x,59),RULE)
    length=proof['track_length_m']
    finish=info['termination_reason']=='lap_complete'
    approach=info['native_out_lap']
    invalid=not info['lap_valid']
    distance=length if finish else max(0,reading.progress-proof['approach_m'])
    draw.rectangle((0,76,1279,80), RULE)
    if distance>0:
        draw.rectangle((0,76,round(1279*distance/length),80),color)
    for x in (219,601,931):
        draw.line((x,102,x,191),RULE)
    text(draw,128,133,f'{reading.speed:.0f}',57,anchor='rm')
    text(draw,137,144,'km/h',18,MUTE)
    text(draw,110,178,f'Peak  {reading.peak:.1f}',19,MUTE,'mm')
    inputs(draw,242,114,reading)
    status='APPROACH' if approach else 'VALID LAP' if finish else 'LAP TIME'
    if invalid:
        status=(info['termination_reason'] or 'invalid lap').upper().replace('_',' ')
    ms=None if approach else info['native_last_lap_ms'] if finish else info['native_current_lap_ms']
    text(draw,766,116,status,16,RED if invalid else MUTE,'mm')
    text(draw,766,159,clock(ms),42,color,'mm')
    text(draw,1106,116,'TO TIMING LINE' if approach else 'ON-ROAD LAP DISTANCE',16,MUTE,'mm')
    label=f"{max(0,proof['approach_m']-reading.progress):,.0f} m" if approach else f'{distance:,.0f} / {length:,.0f} m'
    text(draw,1106,159,label,31,TEXT,'mm')
    return pic


def build(folder, video):
    drive, infos=load(folder)
    count=len(infos)
    def render():
        for source, reading, info in zip(decode(drive,0,count),drive.frames,infos,strict=True):
            yield compose([source],panel(drive.evidence,reading,info),76)

    if video.exists() or video.with_suffix('.json').exists():
        raise FileExistsError(video)
    encode(video,render())
    result=dict(name=drive.evidence['name'],driver=NAMES[drive.evidence['driver']],
        frames=count,fps=FPS,original_sha256=digest(drive.video),output_sha256=digest(video),
        audit_sha256=digest(folder/'audit.json'),verification=verify(video,render(),count))
    video.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('video',type=Path)
    p.add_argument('--audio',type=Path)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if args.audio and args.output:
        result=mux(args.video,args.audio,args.output,args.folder/'native-canvas.mp4')
        with args.output.with_suffix('.json').open('x') as stream:
            json.dump(result,stream,indent=2)
            stream.write('\n')
    elif args.audio or args.output:
        p.error('Supply both --audio and --output')
    else:
        build(args.folder,args.video)
