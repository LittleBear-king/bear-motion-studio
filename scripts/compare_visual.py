"""Reproducible inspection sheet; keep design reference separate from actual renders.

No identity or physical-quality score. Optional ROI reports brightness counts
only when both A/B images have identical native resolutions.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw


def brightness_count(image,roi,threshold):
    x1,y1,x2,y2=roi
    if not (0<=x1<x2<=image.width and 0<=y1<y2<=image.height):raise ValueError('ROI outside native image')
    a=np.asarray(image.convert('RGB'),dtype=float)[y1:y2,x1:x2]/255.
    return int(np.count_nonzero(a@np.array([.2126,.7152,.0722])>threshold))


def main():
    p=argparse.ArgumentParser();p.add_argument('--reference',type=Path);p.add_argument('--before',type=Path,required=True);p.add_argument('--after',type=Path,required=True);p.add_argument('--roi',nargs=4,type=int);p.add_argument('--threshold',type=float,default=.36);p.add_argument('--panel',type=int,default=480);p.add_argument('--dest',type=Path,required=True);a=p.parse_args()
    if not 0<=a.threshold<=1 or a.panel<64:raise ValueError('Invalid threshold/panel size')
    inputs=([('DESIGN REFERENCE - NOT A RENDER',a.reference)] if a.reference else [])+[('BEFORE - ACTUAL 3D',a.before),('AFTER - ACTUAL 3D',a.after)]
    canvas=Image.new('RGB',(a.panel*len(inputs),a.panel+42),(23,24,29));draw=ImageDraw.Draw(canvas);report={'inputs':[],'scope':'Inspection sheet only; not an identity or film-quality score'}
    images=[]
    for i,(label,path) in enumerate(inputs):
        image=Image.open(path).convert('RGB');images.append(image);thumb=image.copy();thumb.thumbnail((a.panel,a.panel),Image.Resampling.LANCZOS)
        canvas.paste(thumb,(i*a.panel+(a.panel-thumb.width)//2,42+(a.panel-thumb.height)//2));draw.text((i*a.panel+12,13),label,fill='white')
        report['inputs'].append({'label':label,'name':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'size':list(image.size)})
    if a.roi:
        b,c=images[-2:]
        if b.size!=c.size:raise ValueError('Matched ROI needs identical native dimensions')
        report['roi']={'bounds':a.roi,'threshold':a.threshold,'before_count':brightness_count(b,a.roi,a.threshold),'after_count':brightness_count(c,a.roi,a.threshold),'scope':'display luminance count, affected by lighting and shading; not physical exposed area'}
    a.dest.parent.mkdir(parents=True,exist_ok=True);canvas.save(a.dest);a.dest.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
if __name__=='__main__':main()
