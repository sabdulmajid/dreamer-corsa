"""Plot the two generated road centre lines with measured reference braking bins."""
from pathlib import Path
import argparse
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def draw(tracks,output):
    ratio=2
    im=Image.new('RGB',(1080*ratio,512*ratio),'#0c131c')
    pen=ImageDraw.Draw(im)
    def label(x,y,value,size=20,bold=False,color='#eaf1f6',anchor='lm'):
        try:
            font=ImageFont.truetype('Arial Bold.ttf' if bold else 'Arial.ttf', size*ratio)
        except OSError:
            font=ImageFont.load_default(size*ratio)
        pen.text((x*ratio,y*ratio),value,font=font,fill=color,anchor=anchor)
    def line(coords,color,w):
        pen.line([(round(x*ratio),round(y*ratio)) for x,y in coords],fill=color,width=round(w*ratio),joint='curve')
    label(30,33,'LC26   /   Generated training circuits',24,True)
    label(1050,33,'Reference driver',19,color='#bccbd6',anchor='rm')
    line([(30,64),(1050,64)],'#394752',1)
    line([(540,88),(540,433)],'#394752',1)
    charts=[]
    for folder,log in tracks:
        proof=json.loads(log.read_bytes())
        manifest=json.loads((folder/'manifest.json').read_bytes())
        if not (proof['track_id']==manifest['track_id'] and proof['reference_valid'] and
                proof['replay']['maxActionDiff']<1e-5 and proof['split']=='train'):
            raise ValueError('Expected verified training replay')
        road=json.loads((folder/'track_data.json').read_bytes())['samples']
        # The game projects forward along +X at the line. Positive Z is road right.
        pts=np.array([[r['p'][0],r['p'][2]] for r in road])
        coords=pts-(pts.min(0)+pts.max(0))/2
        charts.append((coords,np.array([r['s'] for r in road]),manifest,proof))
    scale=min(min(456/np.ptp(p[:,0]),257/np.ptp(p[:,1])) for p,*_ in charts)
    for i,(p,s,manifest,proof) in enumerate(charts):
        x=270+540*i
        p=p*scale+[x,301]
        g=manifest['geometry']
        label(x,100,f"Seed {manifest['seed']}    /    {proof['game_length_m']/1000:.3f} km",23,True,anchor='mm')
        label(x,132,f"{g['left_arcs']} left arcs    ·    {g['right_arcs']} right arcs",18,color='#adc1d0',anchor='mm')
        line([*p,p[0]],'#83d7ff',7)
        for b in proof['brake_bins_10m']:
            cx,cy=[np.interp(10*b+5,s,axis) for axis in p.T]
            pen.ellipse(((cx-6)*ratio,(cy-6)*ratio,(cx+6)*ratio,(cy+6)*ratio),fill='#ff945c')
        a,b=p[0]
        line([(a,b-12),(a,b+12)],'#d2fa64',5)
        line([(a+11,b-8),(a+21,b),(a+11,b+8)],'#d2fa64',4)
    line([(30,449),(1050,449)],'#394752',1)
    line([(34,481),(64,481)],'#83d7ff',6)
    label(78,481,'Road centre',18)
    line([(252,471),(252,491)],'#d2fa64',4)
    label(270,481,'Start and finish',18)
    pen.ellipse((465*ratio,475*ratio,477*ratio,487*ratio),fill='#ff945c')
    label(488,481,'Brake request ≥ 5% in a 10 m section',18)
    line([(1048-200*scale,473),(1048,473)],'#adbbc9',3)
    label(1048-100*scale,492,'200 m',16,color='#adbbc9',anchor='mm')
    im.resize((1080,512),Image.Resampling.LANCZOS).save(output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--course',nargs=2,type=Path,action='append',required=True)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    if len(a.course)!=2:
        p.error('Supply two course and replay pairs')
    draw(a.course,a.output)
