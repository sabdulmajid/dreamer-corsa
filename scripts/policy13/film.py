"""Show the actual policy pixels, recorded poses and controls at each decision."""
from pathlib import Path
from functools import lru_cache
import argparse
import json
import gzip
import subprocess

import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scripts.evidence.audit_game import sha256,require,audit_records

W,H=1280,720
INK='#f6f7f9'
MUTED='#aab8c5'
TRACK='#304354'
TEAL='#54e8c8'
GOLD='#ffbd66'
PINK='#ff7b81'
BG='#0c121b'
PANEL='#141f2b'
FONT='/System/Library/Fonts/Supplemental/'


@lru_cache(None)
def font(px,bold):
    return ImageFont.truetype(FONT+('Arial Bold.ttf' if bold else 'Arial.ttf'),px)


def text(draw,x,y,msg,size,color=INK,bold=True,anchor='lm'):
    draw.text((x,y),str(msg),font=font(size,bold),fill=color,anchor=anchor)


def clock(t):
    return f'{t//60000}:{(t//1000)%60:02d}.{t%1000:03d}'


def load(folder, audit=None):
    r=json.loads((audit or folder/'verified.json').read_bytes())
    if isinstance(r,list):
        require(len(r)==1,'One original required')
        r=r[0]
    p=folder/'trace.jsonl.gz'
    require(r['inputs_sha256']==sha256(folder/'inputs.npz') and r['trace_sha256']==sha256(p),'Recording hash')
    with gzip.open(p,'rt') as f:rows=list(map(json.loads,f))
    require(len(rows)==r['actions']+1==r['reproduced_actions']+1 and r['native_valid_lap'] and
            sum(r['sector_ms'])==r['native_lap_ms'] and not r['contact_s'] and not r['off_track_s'],'Finish')
    checked=audit_records(rows,np.array([x['action'] for x in rows],np.float32))
    require(all(r[k]==v for k,v in checked.items()),'Physics audit')
    road=np.array([x['info']['track_s_m']-(5340 if x['info']['native_out_lap'] else 0) for x in rows])
    road[-1]=5340
    time=np.array([x['info']['native_current_lap_ms'] for x in rows])
    time[-1]=r['native_lap_ms']
    start=np.argmax(road>=0)
    require(np.all(np.diff(road)>0) and np.all(np.diff(time[start:])>0),'First forward pass only')
    time[:start]=0
    return r,rows,road,time


def drawfilm(a):
    r,rows,road,time=load(a.run)
    b,_,s,t=load(a.reference,a.baseline_audit)
    require(b['native_lap_ms']==105642 and b['track_sha256']==r['track_sha256'] and
            r['camera']=='recovery_actor' and r['mix']==.4,'Wrong comparison')
    ref=s>0
    delta=np.interp(road,np.r_[0,s[ref]],np.r_[0,t[ref]])-time
    development=r['policy_seed']==9
    with np.load(a.run/'inputs.npz',allow_pickle=False) as z:images=z['image']
    require(images.shape==(len(rows),64,64,3) and images.dtype==np.uint8,'Observation shape')
    speed=np.array([x['state']['speed_mps']*3.6 for x in rows])
    xyz=np.array([x['state']['position'] for x in rows])
    xy=xyz[:,[0,2]]
    xy=(xy-(xy.min(0)+xy.max(0))/2)*min(316/np.ptp(xy[:,0]),225/np.ptp(xy[:,1]))+[1060,262]
    grid=[tuple(z) for z in xy]
    start=int(np.argmax(road>=0))
    panel=Image.new('RGB',(W,H),BG)
    g=ImageDraw.Draw(panel)
    g.rectangle([0,0,9,H],fill=TEAL)
    text(g,42,43,'DREAMER CORSA',30)
    text(g,347,43,'RISE SHORT   /   LC26',21,MUTED)
    label='DEVELOPMENT' if development else 'EVALUATION'
    text(g,1238,43,f'{label}   /   SEED {r["policy_seed"]}   /   {r["model_sha256"][:8]}',18,MUTED,anchor='rm')
    g.line((42,82,1238,82),fill=TRACK,width=2)
    text(g,42,114,'DRIVER VIEW',19,TEAL)
    text(g,554,114,'64 × 64    /    25 Hz',18,MUTED,anchor='rm')
    g.rectangle((590,141,1238,400),fill=PANEL)
    text(g,618,174,'LAP TIME',17,MUTED)
    text(g,618,302,'SPEED',17,MUTED)
    text(g,823,354,'km/h',22,MUTED)
    g.line(grid[start:],fill='#465c71',width=7,joint='curve')
    text(g,595,448,'THROTTLE',17,MUTED)
    text(g,595,501,'BRAKE',17,MUTED)
    text(g,595,554,'STEERING',17,MUTED)
    text(g,595,628,'VS PREVIOUS BEST    1:45.642',17,MUTED)
    g.line((42,666,1238,666),fill=TRACK,width=2)
    text(g,42,693,'Recorded camera and commands   /   LC26 engine replay',18,MUTED,False)
    text(g,1238,693,'40% RECOVERY ACTOR    +    60% ORIGINAL',17,TEAL,anchor='rm')

    def render(i):
        canvas=panel.copy()
        canvas.paste(Image.fromarray(images[i]).resize((512,512),Image.Resampling.NEAREST),(42,141))
        g=ImageDraw.Draw(canvas)
        final=i==len(rows)-1
        text(g,618,236,'RUN-UP' if i<start else clock(int(time[i])),54 if i>=start else 43,TEAL if final else INK)
        text(g,618,355,f'{speed[i]:.1f}',61)
        if i>start:g.line(grid[start:i+1],fill=TEAL,width=6,joint='curve')
        x,y=grid[i]
        g.ellipse((x-8,y-8,x+8,y+8),fill=INK,outline=BG,width=2)
        steer,pedal=rows[i]['action']
        for j,(v,col) in enumerate(((max(0,pedal),TEAL),(max(0,-pedal),PINK),(steer,INK))):
            y=448+53*j
            l=730 if j<2 else 933
            right=l+v*(406 if j<2 else 203)
            g.rectangle((730,y-7,1136,y+7),fill=TRACK)
            if j==2:g.line((933,y-13,933,y+13),fill=MUTED,width=2)
            if v:g.rectangle((min(l,right),y-7,max(l,right),y+7),fill=col)
            val=(f'{v:+.0%}' if j==2 else f'{v:.0%}') if not final else '—'
            text(g,1238,y,val,21,col,anchor='rm')
        if i<start:
            text(g,1238,628,f'{-road[i]:.0f} m TO START',22,MUTED,anchor='rm')
        else:
            gain=delta[i]
            tag='AHEAD' if gain>=0 else 'BEHIND'
            text(g,1238,628,f'{abs(gain)*.001:.3f} s  {tag}',26,TEAL if gain>=0 else GOLD,anchor='rm')
        if final:
            g.rectangle((42,578,553,653),fill=PANEL)
            text(g,298,616,'VALID LAP   '+clock(r['native_lap_ms']),28,TEAL,anchor='mm')
        return canvas

    a.out.mkdir(parents=True,exist_ok=True)
    if a.preview:
        render(len(rows)//2).save(a.out/'preview.png')
        render(len(rows)-1).save(a.out/'finish.png')
        return
    output=a.out/'camera.mp4'
    proc=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','25',
                           '-i','pipe:0','-an','-c:v','libx264','-threads','3','-preset','veryfast','-crf','18',
                           '-pix_fmt','yuv420p','-movflags','+faststart',str(output)],stdin=subprocess.PIPE)
    with proc.stdin:
        for i in range(len(rows)+50):
            proc.stdin.write(render(min(i,len(rows)-1)).tobytes())
    require(proc.wait()==0,'Film encoding failed')
    with gzip.open(a.run/'trace.jsonl.gz','rb') as src,(a.out/'states.jsonl').open('xb') as dst:
        for l in src:dst.write(l)
    meta={k:r[k] for k in ('weights_sha256','model_sha256','game_commit','policy_seed','native_lap_ms','trace_sha256',
                           'sector_ms','track_sha256','inputs_sha256','reproduced_actions','mix')}
    meta.update(footage='Recorded 64x64 observations in order. Map drawn from recorded positions for display only.',
                timing='One frame per decision plus the final observation and two seconds of finish hold. Gap uses distance interpolation.',
                reference_sha256=b['trace_sha256'],reference_ms=b['native_lap_ms'],development=development,
                first_timed_observation=start,observations=len(rows),frames=len(rows)+50,renderer_sha256=sha256(Path(__file__)))
    (a.out/'video.json').write_text(json.dumps(meta,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('run','reference','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--baseline-audit',type=Path)
    p.add_argument('--preview',action='store_true')
    drawfilm(p.parse_args())
