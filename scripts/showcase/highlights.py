"""Edit the four soundtracks and their corresponding LibreCorsa films together.

Download early-brake.mp4, turn-seven.mp4, forecast.mp4 and training-roads.mp4
from the showcase release into a folder. Run from the repository root with
FFmpeg on PATH. Pass --verify to check an existing film and its JSON report.

    PYTHONPATH=python:. python scripts/showcase/highlights.py folder
"""
from argparse import ArgumentParser
from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import av
import numpy as np
from PIL import Image, ImageDraw

from scripts.pace.overlay import BG, LIME, MUTE, RULE, HEIGHT, WIDTH, FPS, digest, text

HEADER, RATE = 108, 48000
BLOCK = RATE//FPS


@dataclass(frozen=True)
class Cut:
    name: str
    start: int  # inclusive source video frame
    end: int    # exclusive source video frame
    repeat: int
    title: str
    caption: str

    @property
    def length(self):
        return (self.end-self.start)*self.repeat

    @property
    def samples(self):
        return self.start*self.repeat*BLOCK,self.end*self.repeat*BLOCK


CUTS = (
    Cut('early-brake',1040,1320,1,'A clean lap in 1:48.464',
        'Early Brake slows from 257 to 98 km/h in three seconds.'),
    Cut('turn-seven',0,226,1,'Two approaches to Turn 7',
        'At 3,400 m, Balanced uses 2% throttle. Attack uses 100% and then runs wide.'),
    Cut('forecast',128,256,2,'Dreamer predicts the next 1.28 seconds',
        'In both examples, repeating the last image gives a lower average pixel error.'),
    Cut('training-roads',80,335,1,'Two more training circuits',
        'Early Brake crashes on both. Each view freezes when that run ends.'),
)


def chapter(i, cut):
    panel = Image.new('RGB',(WIDTH,HEADER),'#15202D')
    draw = ImageDraw.Draw(panel)
    text(draw,26,34,cut.title,33,limit=1000)
    text(draw,26,77,cut.caption,23,'#CAD6E5',bold=False,limit=1020)
    text(draw,1254,34,f'{i+1:02d}  /  {len(CUTS):02d}',24,LIME,'rm')
    for j in range(len(CUTS)):
        x = 1086+44*j
        draw.rectangle((x,73,x+35,77),fill=LIME if i==j else MUTE if j<i else RULE)
    return panel


def encode(folder, output, temp):
    args = ['ffmpeg','-v','error','-nostdin','-n']
    graph, parts = [], []
    for i,cut in enumerate(CUTS):
        path = folder/(cut.name+'.mp4')
        with av.open(str(path)) as media:
            streams(media,cut.repeat)
        banner = temp/f'{i}.png'
        chapter(i,cut).save(banner)
        args += ['-i',str(path),'-loop','1','-framerate',str(FPS),'-i',str(banner)]
        # Both trims start on the same source frame. Use the forecast's existing
        # half-speed audio and display each of its 12.5 Hz frames twice.
        first,end = cut.samples
        graph += [
            f'[{2*i}:v]trim=start_frame={cut.start}:end_frame={cut.end},setpts=PTS-STARTPTS,'
            f'fps={FPS},scale=-2:{HEIGHT},pad={WIDTH}:{HEIGHT}:(ow-iw)/2:0:color={BG},'
            f'setsar=1,format=yuv420p[camera{i}]',
            f'[{2*i+1}:v]trim=end_frame={cut.length},format=yuv420p[title{i}]',
            f'[title{i}][camera{i}]vstack=shortest=1[v{i}]',
            f'[{2*i}:a]atrim=start_sample={first}:end_sample={end},asetpts=PTS-STARTPTS,'
            f'afade=t=in:ns=480,afade=t=out:ss={end-first-480}:ns=480[a{i}]',
        ]
        parts.append(f'[v{i}][a{i}]')
    graph.append(''.join(parts)+f'concat=n={len(CUTS)}:v=1:a=1[v][a]')
    subprocess.run(args + ['-filter_complex',';'.join(graph),'-map','[v]','-map','[a]',
        '-c:v','libx264','-preset','veryfast','-threads','4','-crf','21','-maxrate','2450k',
        '-bufsize','3800k','-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-movflags','+faststart',
        str(output)],check=True)


def audio(path):
    command = ['ffmpeg','-nostdin','-v','error','-i',str(path),'-vn','-f','f32le','pipe:1']
    return np.frombuffer(subprocess.check_output(command),dtype='<f4').reshape(-1,2)


def streams(media, repeat=1):
    v,a = media.streams.video[0], media.streams.audio[0]
    if v.start_time or a.start_time or v.average_rate*repeat!=FPS or a.rate!=RATE or a.channels!=2:
        raise ValueError('Unexpected video or audio clock')
    return v,a


def luma(frame):
    plane = frame.planes[0]
    rows = np.frombuffer(plane,dtype=np.uint8).reshape(plane.height,plane.line_size)
    return rows[:,:plane.width]


def verify_cut(path, cut, start, frames, sound):
    """Check every cut against its source after resizing and lossy recompression."""
    first,end = cut.samples
    with av.open(str(path)) as source:
        video,track = streams(source,cut.repeat)
        if video.frames<cut.end or track.duration*track.time_base<Fraction(end,RATE):
            raise ValueError(f'Short source {path.name}')
        width = 2*round(video.width*HEIGHT/video.height/2)
        x = (WIDTH-width)//2
        source.seek(int(Fraction(first,RATE)/video.time_base),stream=video)
        decoded = (f for f in source.decode(video) if f.pts*f.time_base>=Fraction(first,RATE))
        worst = 0.
        for i in range(cut.length):
            if i%cut.repeat==0:
                src = next(decoded)
                if src.pts*src.time_base!=Fraction(first+i*BLOCK,RATE):
                    raise ValueError(f'Wrong source timestamp in {path.name}')
                expected = luma(src.reformat(width=width,height=HEIGHT))[::2,::2].astype(np.int16)
            actual = next(frames)
            if actual.pts*actual.time_base!=Fraction(start+i,FPS):
                raise ValueError(f'Wrong output timestamp at {start+i}')
            values = luma(actual)[HEADER::2,x:x+width:2]
            worst = max(worst,float(np.abs(values-expected).mean()))
    # Exclude the short fades. Compare both stereo channels at native sample rate.
    a = audio(path)[first+480:end-480].flatten().astype(np.float64)
    b = sound[start*BLOCK+480:(start+cut.length)*BLOCK-480].flatten().astype(np.float64)
    similarity = float((a@b)/max(1e-12,np.linalg.norm(a)*np.linalg.norm(b)))
    if worst>8 or not similarity>=.97:
        raise ValueError(f'Unexpected video or audio in {path.name}: {worst}, {similarity}')
    return dict(source=path.name,sha256=digest(path),source_fps=FPS/cut.repeat,
                source_frames=[cut.start,cut.end],source_s=[first/RATE,end/RATE],
                film_frames=[start,start+cut.length],film_s=[start/FPS,(start+cut.length)/FPS],
                title=cut.title,caption=cut.caption,checked_frames=cut.length,
                max_camera_luma_mae_2px_grid=round(worst,3),stereo_cosine=round(similarity,5))


def inspect(folder, output):
    count = sum(c.length for c in CUTS)
    cuts = []
    with av.open(str(output)) as film:
        video,track = streams(film)
        if ((video.width,video.height)!=(WIDTH,HEIGHT+HEADER) or video.frames!=count
                or track.duration*track.time_base!=Fraction(count,FPS)):
            raise ValueError('Unexpected output duration or dimensions')
        frames, sound, start = film.decode(video), audio(output), 0
        for cut in CUTS:
            cuts.append(verify_cut(folder/(cut.name+'.mp4'),cut,start,frames,sound))
            start += cut.length
        if next(frames,None) is not None:
            raise ValueError('Extra frames')
    return dict(file=output.name,sha256=digest(output),bytes=output.stat().st_size,
                fps=FPS,frames=count,duration_s=count/FPS,audio_hz=RATE,
                method='Zero-based ranges exclude the end. Full views fit below each caption. '
                       'The forecast repeats each frame twice to retain half-speed playback. '
                       'Audio uses the same intervals, with 10 ms fades at each edge. '
                       'Stereo similarity excludes those fades. No added music.',
                cuts=cuts)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--verify',action='store_true')
    a = p.parse_args()
    film = a.folder/'highlights.mp4'
    side = film.with_suffix('.json')
    if a.verify:
        if inspect(a.folder,film)!=json.loads(side.read_bytes()):
            raise ValueError('Highlights sidecar changed')
    else:
        if side.exists() or film.exists():
            p.error('Output exists. Use --verify to check it.')
        with TemporaryDirectory(dir=a.folder) as tmp:
            path = Path(tmp)/film.name
            encode(a.folder,path,Path(tmp))
            report = inspect(a.folder,path)
            path.rename(film)
            side.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(film.name,'verified',film.stat().st_size,'bytes')
