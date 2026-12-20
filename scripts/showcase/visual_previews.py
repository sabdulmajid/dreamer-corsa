"""Make two compact, silent GIF previews directly from verified native cameras.

For both archived v0.6 previews, pass the archive root and a fresh output folder.
For the v0.7 record lap, pass the Higher Target episode folder, a fresh output
folder and --speed higher-target. Add --verify to check the result.
The archive layout is the same as visual.py. FFmpeg must be on PATH.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from scripts.limit import corner
from scripts.pace.overlay import BG, BLUE, FPS, LENGTH, LIME, MUTE, RED, RULE, TEXT, bar, decode, digest, load_drive, text
from scripts.showcase.visual import NAMES, original

# Three ticks of a 25 Hz camera are exactly 12 GIF centiseconds.
STRIDE = 3
DELAY_MS = 1000*STRIDE//FPS
# Both drivers' first samples beyond 3,400 m land on this stride.
HAIRPIN = range(92,225,STRIDE)
BRAKING = range(1137,1251,STRIDE)


def sample(drive, offsets, start=0):
    """Read each indicated native frame, freezing a stopped drive only at the end."""
    pos = start+offsets[0]
    last = len(drive.frames)-1
    stream = decode(drive,pos,min(last,start+offsets[-1])-pos+1)
    image = next(stream)
    for frame in offsets:
        target = min(last,start+frame)
        while pos<target:
            image = next(stream)
            pos+=1
        yield image,drive.frames[pos],start+frame>last


def pedals(d,x,y,w,f):
    for offset,label,value,color in [(0,'Throttle',f.throttle,LIME),(26,'Brake',f.brake,RED)]:
        text(d,x,y+offset,label,17,MUTE)
        bar(d,x+78,y+offset,w-141,value,color)
        text(d,x+w,y+offset,f'{value*100:.0f}%',17,TEXT,'rm')


def speed(d,x,y,f):
    text(d,x+62,y,f'{f.speed:.0f}',36,TEXT,'rm')
    text(d,x+68,y+5,'km/h',16,MUTE)


def hairpin_preview(root):
    corner.check_road()
    traces = [corner.load(root/'pace5-cluster',n) for n in ('a','c')]
    _,report = original('corner')
    if any(t.report()!=report['runs'][t.name] for t in traces) or HAIRPIN[-1]>=report['frames']:
        raise ValueError('Expected the original Savanna comparison')
    streams = [sample(t.drive,HAIRPIN,t.start) for t in traces]
    for frames in zip(*streams,strict=True):
        pic = Image.new('RGB',(832,352),BG)
        d = ImageDraw.Draw(pic)
        for x,t,(camera,f,held),color in zip((0,416),traces,frames,(BLUE,LIME),strict=True):
            outside = t.off_ms[f.index]>0
            status = 'Off track · held' if held else 'Off track' if outside else 'On track'
            text(d,x+16,23,NAMES[t.name.lower()],21,color)
            text(d,x+152,23,f'{f.distance:,.0f} m',17,MUTE)
            text(d,x+400,23,status,18,RED if outside else TEXT,'rm')
            d.rectangle((x,43,x+415,45),fill=RED if outside else color)
            pic.paste(camera.to_image().resize((416,234),Image.Resampling.LANCZOS),(x,46))
            speed(d,x+16,315,f)
            pedals(d,x+146,302,254,f)
        d.line((415,0,415,351),RULE,2)
        yield pic


def record_preview(root):
    drive = load_drive(root/'pace5-cluster/pace5-d/run/train-evaluation/episode-000')
    _,report = original('pace-d')
    source, = report['sources']
    if (not drive.valid or drive.video_sha!=source['input_video_sha256']
            or drive.checkpoint!=source['checkpoint_sha256'] or drive.log_sha!=source['input_log_sha256']
            or drive.result!=source['result'] or BRAKING[-1]>=report['frames']):
        raise ValueError('Expected the audited fastest camera lap')
    yield from lap_preview(drive, NAMES['d'], BRAKING)


def lap_preview(drive, name, offsets):
    for camera,f,_ in sample(drive,offsets):
        pic = Image.new('RGB',(736,534),BG)
        d = ImageDraw.Draw(pic)
        text(d,18,24,name,22,LIME,limit=146)
        text(d,168,24,'LC26    /    RISE Short',19,TEXT)
        text(d,555,25,'Clean lap',17,MUTE,'rm')
        text(d,718,24,drive.result,26,LIME,'rm')
        pic.paste(camera.to_image().resize((736,414),Image.Resampling.LANCZOS),(0,48))
        d.rectangle((0,462,735,464),fill=RULE)
        d.rectangle((0,462,round(735*f.distance/LENGTH),464),fill=LIME)
        speed(d,21,497,f)
        pedals(d,169,485,286,f)
        text(d,486,485,'Steering',17,MUTE)
        turn = round(100*f.steer)
        text(d,718,485,f'{turn:+d}%' if turn else '0%',17,TEXT,'rm')
        bar(d,486,511,232,f.steer,BLUE,True)
        yield pic


def verify_gif(path, images):
    """Check each displayed image and its duration against the intended source."""
    worst=0.
    with Image.open(path) as gif:
        if gif.n_frames!=len(images) or gif.info.get('loop')!=0:
            raise ValueError('Incorrect frame count or loop')
        for i,image in enumerate(images):
            gif.seek(i)
            if gif.info.get('duration')!=DELAY_MS or gif.size!=image.size:
                raise ValueError('Incorrect duration or size')
            diff=np.abs(np.asarray(gif.convert('RGB'),dtype=np.int16)-np.asarray(image))
            worst=max(worst,float(diff.mean()))
    if worst>10:
        raise ValueError('GIF differs from intended source frames')
    return dict(sha256=digest(path),bytes=path.stat().st_size,frames=len(images),
                duration_ms=len(images)*DELAY_MS,max_frame_rgb_mae=worst)


def write_gif(path, images):
    w,h = images[0].size
    graph = ('[0:v]split[a][b];[a]palettegen=max_colors=224[p];'
             '[b][p]paletteuse=dither=bayer:bayer_scale=3')
    command = ['ffmpeg','-nostdin','-loglevel','error','-n','-f','rawvideo',
               '-pix_fmt','rgb24','-s',f'{w}x{h}','-r',f'{FPS}/{STRIDE}','-i','pipe:0',
               '-filter_complex',graph,'-loop','0',str(path)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
        for pic in images:
            proc.stdin.write(pic.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('GIF encoding failed')


def speed_preview(episode, name, folder, verify):
    """Select a three-second braking interval in the West Hill approach."""
    archive = Path(__file__).resolve().parents[2] / 'evidence/speed'
    report = json.loads((archive / name / 'compact.json').read_bytes())
    drive = load_drive(episode)
    if (not drive.valid or drive.checkpoint != report['checkpoint_sha256']
            or drive.video_sha != report['native_video_sha256']
            or drive.frames[-1].ms != report['native_ms']):
        raise ValueError('Expected a verified lap and matching checkpoint')
    frames = drive.frames
    start = max(range(38 * FPS, 49 * FPS),
                key=lambda i: frames[i].speed - frames[i+3*FPS].speed)
    end = start + 3*FPS
    offsets = range(start-15, start-15+len(BRAKING)*STRIDE, STRIDE)
    images = list(lap_preview(drive, name.replace('-', ' ').title(), offsets))
    path = folder / 'record-lap.gif'
    if not verify:
        write_gif(path, images)
    return dict(driver=name, source_sha256=drive.video_sha, first_frame=offsets[0],
                stride=STRIDE, interval_s=[start/FPS,end/FPS],
                speed_kmh=[round(frames[i].speed,1) for i in (start,end)],
                **verify_gif(path,images))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--speed', choices=('corner-exit', 'sprint', 'higher-target'),
                   help='Create only a speed-study GIF. Pass the episode as archive.')
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    if a.speed:
        print(json.dumps(speed_preview(a.archive,a.speed,a.out,a.verify),indent=2))
        raise SystemExit
    for name,render in [('south-hairpin',hairpin_preview),('record-lap',record_preview)]:
        images=list(render(a.archive))
        path=a.out/(name+'.gif')
        if not a.verify:
            write_gif(path,images)
        print(name,json.dumps(verify_gif(path,images)))
