"""Show telemetry outside the recorded LC26 camera, or compare two timed lap excerpts at 1×.

PYTHONPATH=python python scripts/pace/overlay.py EPISODE lap.mp4
PYTHONPATH=python python scripts/pace/overlay.py OLD comparison.mp4 --beside NEW --seconds 20
"""
import argparse
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from corsa_env.game_lap import valid_native_lap

WIDTH, HEIGHT, FPS = 1280, 720, 25
LENGTH = 5340
BG, RULE, TEXT, MUTE = '#0B1119', '#303C4A', '#F4F7FA', '#A8B7C8'
LIME, BLUE, RED, AMBER = '#D0F955', '#73D8FF', '#FF705E', '#FFCA62'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def clock(ms):
    if ms is None:
        return '--:--.---'
    minutes, rest = divmod(round(ms), 60000)
    return f'{minutes}:{rest // 1000:02}.{rest % 1000:03}'


@dataclass(frozen=True)
class Sample:
    index: int
    ms: int | None
    speed: float
    peak: float
    distance: float
    steer: float
    throttle: float
    brake: float
    sectors: tuple
    status: str


def sample(row, capture, i, previous_peak):
    s, info = row['state'], row['info']
    fidelity = info['fidelity']
    if (info['track_id'] != 'rwanda_official_short' or info['track_length_m'] != LENGTH
            or info['vehicle'] != 'lc26' or info['camera'] != 'tv_pod'
            or fidelity['original_car_mesh_loaded'] is not True
            or fidelity['original_track_mesh_loaded'] is not True
            or fidelity['procedural_fallback_visible'] is not False
            or info['environment'] != 'actual_librecorsa_drive_session_v1'
            or info['controller_kind'] != 'external_agent' or info['mode'] != 'agent'
            or info['teacher_enabled'] is not False or info['ai_autopilot'] is not False
            or info['native_ai_execution_enabled'] is not False or info['human_input_enabled'] is not False):
        raise ValueError('Expected an external agent alone in the original LC26 on RISE Short')
    if (capture['frame_index'] != i or s['step_id'] != i or s['tick'] != 20*i
            or (capture['width'], capture['height']) != (WIDTH, HEIGHT)
            or not re.fullmatch('[0-9a-f]{64}', capture['source_frame_sha256'])
            or info['native_physics_ticks'] != 20*i or info['native_physics_time_ms'] != 40*i
            or not math.isclose(s['sim_time'], i/FPS, abs_tol=1e-8)
            or any(capture[k] != s[k] for k in ('step_id', 'episode_id', 'tick', 'sim_time'))):
        raise ValueError(f'Telemetry and camera do not match at frame {i}')
    # The action attached to this frame produced this state. The next decision has not run yet.
    controls = info['applied_controls_per_tick']
    if len(controls) != (20 if i else 0) or (i and controls[-1]['tick'] != s['tick']):
        raise ValueError(f'Missing applied control at frame {i}')
    steer, gas, brake = (tuple(controls[-1][k] for k in ('steer','throttle','brake'))
                         if controls else (0., 0., 0.))
    speed = s['speed_mps']*3.6
    if not (math.isfinite(speed) and -1 <= steer <= 1 and 0 <= gas <= 1 and 0 <= brake <= 1):
        raise ValueError('Out-of-range telemetry')
    finished = info['native_lap_count'] > info['native_lap_count_at_reset']
    ms = None if info['native_out_lap'] else info['native_current_lap_ms']
    distance = info['track_s_m']
    sectors = tuple(info['native_sector_times_ms'])
    status = 'LAP TIME'
    if finished:
        ms, distance = info['native_last_lap_ms'], LENGTH
        status = 'FINISH'
    elif ms is None:
        distance, sectors, status = distance-LENGTH, (0, 0, 0), 'APPROACH'
    if not info['lap_valid'] or info['off_track_time_s'] or info['wall_contact_time_s']:
        status = 'INVALID'
    return Sample(i, ms, speed, max(previous_peak, speed), distance, steer, gas, brake, sectors, status)


@dataclass
class Drive:
    video: Path
    title: str
    sensors: str
    checkpoint: str
    frames: list
    valid: bool
    reason: str
    video_sha: str
    log_sha: str

    @property
    def color(self):
        return BLUE if self.title.startswith('Dreamer') else LIME

    @property
    def result(self):
        if self.valid:
            return clock(self.frames[-1].ms)
        return {'time_limit': 'Time limit', 'off_track': 'Off track', 'collision': 'Contact'}.get(
            self.reason, 'No valid lap')


def load_drive(folder):
    video = folder/'native-canvas.mp4'
    result = json.loads((folder/'result.json').read_bytes())
    video_sha = digest(video)
    log = folder/'drive.jsonl'
    if log.exists():
        log_sha = digest(log)
        if result['controller'] != 'rise-motion-v1' or result['inputs'] != ['speed_mps','yaw_rate']:
            raise ValueError('Unknown motion controller')
        checkpoint = digest(folder/'model.json')
        if (result['checkpoint_sha256'] != checkpoint or result['drive_sha256'] != log_sha
                or result['video_sha256'] != video_sha):
            raise ValueError('Motion recording does not match its saved result')
        title, sensors = 'Motion spline', 'Speed + yaw rate'
        rows = map(json.loads, log.read_bytes().splitlines())
    else:
        log = folder/'states.json'
        log_sha = digest(log)
        meta = json.loads((folder.parent/'evaluation.json').read_bytes())
        if (meta['backend'] != 'game' or not meta['policy'].startswith('Dreamer')
                or meta['teacher_enabled'] is not False):
            raise ValueError('Expected an in-game Dreamer evaluation')
        checkpoint = meta['checkpoint_sha256']
        title, sensors = 'DreamerV3', 'Camera + speed + yaw rate'
        if meta.get('visual_actor_variant'):
            title += ' + visual actor'
        rows = json.loads(log.read_bytes())
    if not re.fullmatch('[0-9a-f]{64}', checkpoint):
        raise ValueError('Missing checkpoint identity')
    frames = []
    with (folder/'native-canvas-frames.jsonl').open() as captures:
        for i, (row, capture) in enumerate(zip(rows, captures, strict=True)):
            if i == 0:
                episode_id = row['state']['episode_id']
            elif episode_id != row['state']['episode_id']:
                raise ValueError('Multiple episodes in a recording')
            frames.append(sample(row, json.loads(capture), i, frames[-1].peak if frames else 0))
    if len(frames) != result['steps']+1:
        raise ValueError('Frame count differs from the saved result')
    final = row['info']
    valid = valid_native_lap(final)
    if result['valid_lap'] is not valid or (valid and frames[-1].status != 'FINISH'):
        raise ValueError('Native lap validity differs from the saved result')
    return Drive(video, title, sensors, checkpoint, frames, valid,
                 final['termination_reason'], video_sha, log_sha)


@lru_cache(None)
def font(size, bold):
    for name in (('Arial Bold.ttf', 'DejaVuSans-Bold.ttf') if bold else ('Arial.ttf', 'DejaVuSans.ttf')):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


@lru_cache(768)
def lettering(label, size, anchor, bold, limit):
    """Reuse static labels and repeated values to keep up with video encoding."""
    face = font(size, bold)
    while limit and face.getlength(label) > limit and size > 11:
        size -= 1
        face = font(size, bold)
    left, top, right, bottom = face.getbbox(label,anchor=anchor)
    mask = Image.new('L',(right-left,bottom-top))
    ImageDraw.Draw(mask).text((-left,-top),label,255,font=face,anchor=anchor)
    return left,top,mask


def text(draw, x, y, label, size, color=TEXT, anchor='lm', bold=True, limit=None):
    left,top,mask = lettering(label,size,anchor,bold,limit)
    draw.bitmap((x+left,y+top),mask,fill=color)


def bar(draw, x, y, w, amount, color, steer=False):
    draw.rounded_rectangle((x, y-4, x+w, y+4), 4, RULE)
    start = x+w//2 if steer else x
    end = start+round(amount*(w//2 if steer else w))
    if start != end:
        draw.rounded_rectangle((min(start,end), y-4, max(start,end), y+4), 4, color)
    if steer:
        draw.line((start,y-7,start,y+7), TEXT, 2)


def inputs(d, x, y, frame):
    for i, (label, value, color) in enumerate(zip(('Throttle', 'Brake', 'Steer'),
            (frame.throttle, frame.brake, frame.steer), (LIME, RED, BLUE))):
        cy = y+33*i
        text(d,x,cy,label,17,MUTE)
        bar(d,x+84,cy,180,value,color,i==2)
        pct = round(value*100)
        text(d,x+337,cy,f'{pct:+d}%' if i==2 and pct else f'{pct}%',18,anchor='rm')


def progress(frame):
    if frame.ms is None:
        return f'{abs(frame.distance):.0f} m to timing line'
    return f'{frame.distance:,.0f} / 5,340 m'


def full_panel(drive, f):
    """The first 76 rows go above the untouched view. The remainder go below."""
    pic = Image.new('RGB', (WIDTH, 212), BG)
    d = ImageDraw.Draw(pic)
    accent = drive.color
    for x in (20,32,44):
        d.polygon([(x,56),(x+8,56),(x+21,20),(x+13,20)], accent)
    text(d,78,26,'RISE Motordrome Short',23,limit=277)
    text(d,78,52,'LibreCorsa   /   LC26',17,MUTE)
    text(d,385,26,drive.title,22,accent,limit=262)
    text(d,385,52,drive.sensors,17,MUTE,bold=False)
    for x, label, value, color in (
            (673,'CHECKPOINT',drive.checkpoint[:10],TEXT),
            (844,'SIM TIME',clock(40*f.index),TEXT),
            (1032,'VALID LAP' if drive.valid else 'RECORDED RESULT',drive.result,
                accent if drive.valid else AMBER)):
        text(d,x,22,label,14,MUTE)
        text(d,x,50,value,25 if x!=673 else 20,color,limit=189 if x==1032 else 150)
    for x in (366,652,824,1012):
        d.line((x,16,x,59),RULE)
    d.rectangle((0,76,WIDTH-1,80), RULE)
    if f.distance > 0:
        d.rectangle((0,76,round((WIDTH-1)*f.distance/LENGTH),80),accent)
    for x in (219,601,870):
        d.line((x,102,x,191),RULE)
    text(d,128,133,f'{f.speed:.0f}',57,anchor='rm')
    text(d,137,144,'km/h',18,MUTE)
    text(d,110,178,f'Peak  {f.peak:.1f}',19,MUTE,'mm')
    inputs(d,242,114,f)
    text(d,735,110,f.status,15,RED if f.status=='INVALID' else MUTE,'mm')
    text(d,735,146,clock(f.ms),41,accent,'mm',limit=235)
    text(d,735,184,progress(f),17,MUTE,'mm',bold=False)
    current = next((i for i,t in enumerate(f.sectors) if not t),None)
    for i, sector in enumerate(f.sectors):
        x = 947+i*124
        active = i==current and f.status=='LAP TIME'
        text(d,x,119,f'SECTOR {i+1}',14,accent if active else MUTE,'mm')
        text(d,x,154,f'{sector/1000:.3f}' if sector else '--.---',24,TEXT if sector else MUTE,'mm')
        d.rounded_rectangle((x-49,178,x+49,181),2,accent if sector or active else RULE)
    return pic


def comparison_panel(drives, frames):
    pic = Image.new('RGB',(WIDTH,264),BG)
    d = ImageDraw.Draw(pic)
    text(d,22,24,'LibreCorsa    /    LC26    /    RISE Motordrome Short',20)
    text(d,1258,24,'1× speed    /    From each timing line crossing',17,MUTE,'rm')
    for i,(drive,f) in enumerate(zip(drives,frames)):
        x = i*640
        accent = drive.color
        d.rectangle((x,47,x+639,49),accent)
        text(d,x+22,74,drive.title,22,accent,limit=280)
        text(d,x+22,99,drive.sensors,16,MUTE,bold=False)
        text(d,x+615,74,f'Lap   {drive.result}',21,anchor='rm')
        text(d,x+615,99,f'Checkpoint   {drive.checkpoint[:10]}',15,MUTE,'rm')
        d.rectangle((x,116,x+639,119),RULE)
        d.rectangle((x,116,x+round(639*f.distance/LENGTH),119),accent)
        text(d,x+22,154,f'{f.speed:.0f} km/h',32)
        text(d,x+22,200,clock(f.ms),29,accent)
        text(d,x+22,237,progress(f),17,MUTE)
        inputs(d,x+275,158,f)
    for y,z in ((52,115),(120,264)):
        d.line((640,y,640,z),RULE,2)
    return pic


def compose(sources, panel, top):
    """Copy the original YUV planes without an RGB round trip through the scene."""
    band = av.VideoFrame.from_ndarray(np.asarray(panel), format='rgb24').reformat(format='yuv420p')
    height = sources[0].height
    frame = av.VideoFrame(WIDTH, height+panel.height, 'yuv420p')
    for plane_no, dest in enumerate(frame.planes):
        def pixels(p):
            return np.frombuffer(p, dtype=np.uint8).reshape(p.height,p.line_size)[:,:p.width]
        hdr = pixels(band.planes[plane_no])
        h = top if plane_no==0 else top//2
        out = pixels(dest)
        out[:h] = hdr[:h]
        out[h-len(hdr):] = hdr[h:]
        for j,src in enumerate(sources):
            p = pixels(src.planes[plane_no])
            out[h:h+len(p), j*p.shape[1]:(j+1)*p.shape[1]] = p
    return frame


def decode(drive, start, count):
    with av.open(str(drive.video)) as source:
        stream = source.streams.video[0]
        if stream.average_rate != FPS or stream.frames != len(drive.frames):
            raise ValueError('Source frame count or frame rate mismatch')
        if start:
            source.seek(int(start/FPS/stream.time_base),stream=stream)
        index = start
        for frame in source.decode(stream):
            pts = frame.pts*frame.time_base
            if pts < Fraction(start,FPS):
                continue
            if (pts != Fraction(index,FPS) or frame.width != WIDTH or frame.height != HEIGHT
                    or frame.format.name != 'yuv420p'):
                raise ValueError('Invalid camera format or presentation timestamp')
            yield frame
            index += 1
            if index == start+count:
                return
        raise ValueError('Camera stream ended early')


def render(drives, starts, count):
    streams = [decode(drive,start,count) for drive,start in zip(drives,starts)]
    for i, cameras in enumerate(zip(*streams, strict=True)):
        frames = [drive.frames[start+i] for drive,start in zip(drives,starts)]
        if len(drives)==1:
            yield compose(cameras,full_panel(drives[0],frames[0]),76)
        else:
            reduced = [c.reformat(width=640,height=360) for c in cameras]
            yield compose(reduced,comparison_panel(drives,frames),116)


def encode(output, frames):
    with av.open(str(output),'w',options={'movflags':'+faststart'}) as container:
        stream = container.add_stream('libx264', rate=FPS)
        stream.pix_fmt = 'yuv420p'
        stream.options = {'crf':'18','preset':'veryfast','threads':'4'}
        for i,frame in enumerate(frames):
            if i==0:
                stream.width, stream.height = frame.width,frame.height
            frame.pts,frame.time_base = i,Fraction(1,FPS)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def verify(output, frames, count, comparison=False):
    """Check timing, camera content and both telemetry bands after lossy H.264 encoding."""
    top,height = (116,360) if comparison else (76,720)
    worst = dict(header=0.,camera=0.,instruments=0.)

    def luma(frame):
        plane = frame.planes[0]
        return np.frombuffer(plane,dtype=np.uint8).reshape(plane.height,plane.line_size)[:,:plane.width]

    with av.open(str(output)) as video:
        stream = video.streams.video[0]
        if stream.average_rate != FPS or stream.frames != count:
            raise ValueError('Encoded duration or frame rate differs from source')
        for i,(actual,expected) in enumerate(zip(video.decode(stream),frames,strict=True)):
            if actual.pts*actual.time_base != Fraction(i,FPS):
                raise ValueError(f'Unexpected timestamp at frame {i}')
            if (actual.width,actual.height) != (expected.width,expected.height):
                raise ValueError('Encoded dimensions differ from source')
            # Sample a two-pixel grid across all three regions. Compression changes individual values.
            diff = np.abs(luma(actual)[::2,::2].astype(np.int16)-luma(expected)[::2,::2])
            for key,region in zip(worst,np.split(diff,[top//2,(top+height)//2])):
                error = float(region.mean())
                if error > 6:
                    raise ValueError(f'{key} luma differs at frame {i}, MAE {error:.2f}')
                worst[key] = max(worst[key],error)
    return dict(checked_frames=count, max_frame_luma_mae_2px_grid=worst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--beside',type=Path,help='Second completed drive, aligned to the first timed sample')
    parser.add_argument('--seconds',type=int,default=20,help='Comparison length only')
    parser.add_argument('--verify',action='store_true',help='Read and check an existing MP4 and sidecar')
    parser.add_argument('--pace-study',action='store_true',
                        help='Identify the v0.4 and v0.5 drivers from their checkpoint hashes')
    args = parser.parse_args()
    out = args.output
    manifest = out.with_suffix('.json')
    if not args.verify and (out.suffix != '.mp4' or out.exists() or manifest.exists()):
        parser.error('Use a new MP4 filename and leave its JSON sidecar available')
    drives = [load_drive(args.episode)]
    starts = [0]
    count = len(drives[0].frames)
    if args.beside:
        drives.append(load_drive(args.beside))
        if not all(d.valid for d in drives) or args.seconds<1:
            parser.error('Compare two valid laps for a positive number of seconds')
        starts = [next(f.index for f in d.frames if f.ms is not None) for d in drives]
        count = min(args.seconds*FPS,*(len(d.frames)-i for d,i in zip(drives,starts)))
    if args.pace_study:
        data = Path(__file__).resolve().parents[2]/'evidence'
        baseline = json.loads((data/'distill/training-check.json').read_bytes())
        study = json.loads((data/'limit/training.json').read_bytes())
        labels = {baseline['checkpoint_sha256']: 'DreamerV3  /  v0.4'}
        followup = json.loads((data/'limit/d-training.json').read_bytes())
        for key, learner in (study['learners'] | followup['learners']).items():
            labels[learner['checkpoint_sha256']] = 'Pace ' + key.upper() + '  /  DreamerV3'
        for drive in drives:
            if drive.checkpoint not in labels:
                parser.error('Unrecognized driver in the RISE pace study')
            drive.title = labels[drive.checkpoint]
    report = dict(fps=FPS,frames=count,mode='timed_excerpt' if args.beside else 'full_recording',
        controls='Last applied physics tick at the image. Positive steer is right.',
        peak='Highest 25 Hz speed sample since reset, including the approach.',
        sources=[dict(title=d.title,checkpoint_sha256=d.checkpoint, input_video_sha256=d.video_sha,
                      input_log_sha256=d.log_sha,start_frame=i,start_lap_ms=d.frames[i].ms,
                      valid_lap=d.valid,reason=d.reason,result=d.result) for d,i in zip(drives,starts)])
    if args.verify:
        report['output_sha256'] = digest(out)
        if report != json.loads(manifest.read_bytes()):
            raise ValueError('Metadata or file hash differs from the supplied inputs')
        print(json.dumps(verify(out,render(drives,starts,count),count,bool(args.beside))))
        return
    encode(out,render(drives,starts,count))
    with av.open(str(out)) as video:
        stream = video.streams.video[0]
        if stream.average_rate != FPS or stream.frames != count:
            raise RuntimeError('Incorrect encoded duration or frame rate')
    report['output_sha256'] = digest(out)
    manifest.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
