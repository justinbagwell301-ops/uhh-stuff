"""Overlay a front render of a Jak glb on a video frame, scaled so the iris spacing matches (D px) and the eyes line up.
   overlay_ref.py MODEL.glb FRAME.png OUT.png  [lx ly rx ry]   (iris centres in the frame, px; defaults for full_4.5.png)"""
import sys,numpy as np
from gl import load; from rast import *; import realeye
from PIL import Image
import os
FS=float(os.environ.get('FRAME_SCALE',1))          # 2 for the upscaled video (all frame coordinates double)
model,frame,out=sys.argv[1:4]; lx,ly,rx,ry=[FS*v for v in (map(float,sys.argv[4:8]) if len(sys.argv)>7 else (256,343,322,347))]
D=np.hypot(rx-lx,ry-ly); sc=D/0.2418; cx=(lx+rx)/2; cy=(ly+ry)/2        # px per model unit, frame centre of the eyes
box=tuple(int(FS*v) for v in (190,320,360,470)); Z=6/FS
x0=(box[0]-cx)/sc; x1=(box[2]-cx)/sc; y1=2.4855+(cy-box[1])/sc; y0=2.4855-(box[3]-cy)/sc
g,pr,_=load(model); tx=textures(g)
HIDE={'Material__51','Material__50','Material__64','Material__54','Material__71','Material__52'}   # shirt, collar, straps, arms: hide so only the head/neck skin outlines show
nm=[m.name for m in g.materials]; pr=[d for d in pr if nm[d['mat']] not in HIDE]
for d in pr: d.setdefault('N',np.tile([0,0,1.0],(len(d['P']),1))); d['Q']=d['P']; d['NQ']=d['N']
img=render(pr,tx,'front',(x0,y0),(x1,y1),int(round((x1-x0)*sc*Z)),'Q',smooth=True,nkey='NQ',bg=(255,0,255))[0]
ref=Image.open(frame).crop(box).resize((int((box[2]-box[0])*Z),int((box[3]-box[1])*Z)),Image.LANCZOS)
img=img.resize(ref.size)
a=np.asarray(img).astype(float); r=np.asarray(ref).astype(float); mask=(np.abs(a-np.array([255,0,255])).sum(2)>30)[...,None]
blend=np.where(mask,0.5*a+0.5*r,r)
# outline of our silhouette in green over the reference
from scipy.ndimage import binary_erosion
m=mask[...,0]; edge=m&~binary_erosion(m,iterations=3); o=r.copy(); o[edge]=(0,255,0)
Image.fromarray(np.concatenate([np.clip(blend,0,255),o],1).astype(np.uint8)).resize((ref.width,ref.height//2)).save(out) if False else Image.fromarray(np.concatenate([np.clip(blend,0,255),o],1).astype(np.uint8)).save(out)
print('scale px/unit',sc,'D',D)
