"""Render v0.5 camera footage with descriptive display names and the original timing.

Use the original private episodes, including the trajectory and audit files.
From the project root, for example, with an archive named "runs" outside Git:

    PYTHONPATH=python:. python scripts/showcase/visual.py runs output corner
    PYTHONPATH=python:. python scripts/showcase/visual.py runs output corner --verify

The seven stems match the v0.5 release. The source report fixes every timing
offset, cut, model hash and recording identity. No game or policy runs here.
"""

from argparse import ArgumentParser
from dataclasses import replace
from itertools import islice
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import ImageDraw

from corsa_env import ROOT
from scripts.limit import corner
from scripts.pace import overlay
from scripts.variants import compare as variants

NAMES = {'original':'Original', 'a':'Balanced', 'b':'Late Brake', 'c':'Attack', 'd':'Early Brake'}
CIRCUITS = ('Arc Park', 'Switchback')
LAPS = {'pace-d':('d',), 'fastest':('a',), 'compare':('original','a')}
GENERATED = {'generated':None, 'generated-a':'a', 'generated-d':'d'}
CLIPS = (*LAPS, 'corner', *GENERATED)


def original(stem):
    """Bind a presentation file to the older public evidence, including media hashes."""
    folder = 'variants' if stem in GENERATED else 'limit/d' if stem=='pace-d' else 'limit'
    path = ROOT/f'evidence/{folder}/{stem}.json'
    report = json.loads(path.read_bytes())
    manifest = json.loads((ROOT/'evidence/limit/videos.json').read_bytes())['files']
    if report['output_sha256'] != manifest[stem+'.mp4']['sha256'] or report['fps'] != overlay.FPS:
        raise ValueError('The reference film or clock changed')
    return path, report


def laps(root, stem, report):
    drives, starts, names = [], [], []
    for key, spec in zip(LAPS[stem],report['sources'],strict=True):
        run = 'distill-cluster/rise' if key=='original' else f'pace5-cluster/pace5-{key}/run'
        drive = overlay.load_drive(root/run/'train-evaluation/episode-000')
        start = spec['start_frame']
        if (drive.checkpoint!=spec['checkpoint_sha256'] or drive.video_sha!=spec['input_video_sha256']
                or drive.log_sha!=spec['input_log_sha256'] or not drive.valid or drive.result!=spec['result']
                or drive.frames[start].ms!=spec['start_lap_ms']
                or (len(LAPS[stem])==1 and (start or len(drive.frames)!=report['frames']))):
            raise ValueError('The original lap recording or start time differs')
        name = NAMES[key]
        # The v0.5 comparison gives the first driver a blue heading.
        title = 'DreamerV3  /  Original' if key=='original' else name+'  /  DreamerV3'
        drives.append(replace(drive,title=title))
        starts.append(start)
        names.append(name)
    return names, lambda:overlay.render(drives,starts,report['frames'])


def dual(drives, starts, count, draw):
    """Keep each original T6 or development-camera frame. Hold stopped views."""
    streams = [overlay.decode(d,s,min(count,len(d.frames)-s)) for d,s in zip(drives,starts,strict=True)]
    images = [None,None]
    for i in range(count):
        for j,d in enumerate(drives):
            if starts[j]+i < len(d.frames):
                images[j] = next(streams[j]).reformat(width=640,height=360)
        yield overlay.compose(images,draw(i),116)


def hairpin(root, report):
    corner.check_road()
    pair = [corner.load(root/'pace5-cluster',k) for k in ('a','c')]
    if any(t.report()!=report['runs'][t.name] for t in pair):
        raise ValueError('The source for the hairpin comparison changed')
    names = [NAMES[t.name.lower()] for t in pair]

    def panel(i):
        pic = corner.panel(pair,i)
        d = ImageDraw.Draw(pic)
        for x,t,name,color in zip((0,640),pair,names,(overlay.BLUE,overlay.LIME),strict=True):
            # Only the title and its checkpoint move. Retain the off-track indicator.
            d.rectangle((x+10,60,x+337,109),fill=overlay.BG)
            overlay.text(d,x+24,84,name,27,color)
            overlay.text(d,x+183,85,t.drive.checkpoint[:10],16,overlay.MUTE)
        return pic

    return names,lambda:dual([t.drive for t in pair],[t.start for t in pair],report['frames'],panel)


def generated(root, stem, report):
    key = GENERATED[stem]
    directory = {None:'variants', 'a':'pace5-variants', 'd':'pace5-d-variants'}[key]
    folder = f'pace-{key}' if key else 'student'
    pair = []
    for idx, (spec,alias) in enumerate(zip(report['sources'],CIRCUITS,strict=True)):
        drive = variants.load(root/directory/f'{folder}-{idx}',key)
        if dict(drive.evidence,held_frames=report['frames']-len(drive.frames))!=spec:
            raise ValueError('The generated course, actor or timing changed')
        pair.append(replace(drive,evidence=dict(drive.evidence,name=alias)))
    name = NAMES[key or 'original']

    def panel(i):
        pic = variants.panel(pair,i,key)
        d = ImageDraw.Draw(pic)
        d.rectangle((0,0,550,50),fill=overlay.BG)
        overlay.text(d,24,28,name+'   /   Generated circuits',25)
        d.rectangle((0,312,589,359),fill=overlay.BG)
        overlay.text(d,24,333,'DreamerV3   /   '+pair[0].evidence['checkpoint_sha256'][:10]+
                     '   /   No teacher',18,overlay.MUTE)
        return pic

    return [name,*CIRCUITS], lambda:dual(pair,[0,0],report['frames'],panel)


def build(root, output, stem, smoke=False, verify=False):
    path, spec = original(stem)
    video = output/(stem+'.mp4')
    side = video.with_suffix('.json')
    if not verify and (video.exists() or side.exists()):
        raise FileExistsError('Choose an unused output folder or use --verify')
    if stem in LAPS:
        names, source = laps(root,stem,spec)
    elif stem=='corner':
        names, source = hairpin(root,spec)
    else:
        names, source = generated(root,stem,spec)
    count = 4 if smoke else spec['frames']
    if not verify:
        overlay.encode(video,islice(source(),count))
    checks = overlay.verify(video,islice(source(),count),count,comparison=stem not in ('fastest','pace-d'))
    report = dict(original_sha256=spec['output_sha256'],original_report=path.relative_to(ROOT).as_posix(),
                  output_sha256=overlay.digest(video),labels=names,frames=count,fps=overlay.FPS,
                  verification=checks)
    if verify:
        if json.loads(side.read_bytes())!=report:
            raise ValueError('Presentation sidecar changed')
    else:
        with side.open('x') as f:
            json.dump(report,f,indent=2,allow_nan=False)
            f.write('\n')
    print(stem, 'verified frames',count,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('clips',nargs='+',choices=CLIPS)
    opt=p.add_mutually_exclusive_group()
    opt.add_argument('--verify',action='store_true')
    opt.add_argument('--smoke',action='store_true',help='Try four frames without saving a release file')
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    for stem in a.clips:
        if a.smoke:
            with TemporaryDirectory(dir=a.out) as temp:
                build(a.archive,Path(temp),stem,smoke=True)
        else:
            build(a.archive,a.out,stem,verify=a.verify)
