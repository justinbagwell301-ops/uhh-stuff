"""Jak head renders (front, 3/4, more 3/4, profile) next to reference crops. Usage: cmp_ref.py OUT.png model.glb [ref_front.png ref_34.png ref_34b.png ...]"""
import sys,os,numpy as np
from gl import load; from rast import *; import realeye
from skel import R
out=sys.argv[1]; f=sys.argv[2]; refs=sys.argv[3:]; S=int(os.environ.get('CMP_SIZE',460))
g,pr,_=load(f); tx=textures(g); realeye.add(pr,tx,'jak')
for d in pr: d.setdefault('N',np.tile([0,0,1.0],(len(d['P']),1)))
tiles=[]
for ang,tilt in ((0,0),(35,0),(60,0),(90,0)):
    M=R((0,1,0),ang)@R((1,0,0),tilt); c=np.array([0,2.42,0.15])
    for d in pr: d['Q']=(d['P']-c)@M.T+c; d['NQ']=d['N']@M.T
    tiles.append(render(pr,tx,'front',(-0.34,2.12),(0.34,2.76),S,'Q',smooth=True,nkey='NQ')[0])
rows=[tiles]
if refs: rows.append([Image.open(r).convert('RGB').resize((S,S)) for r in refs])
W=Image.new('RGB',(max(len(r) for r in rows)*S,len(rows)*S),(20,20,20))
for j,r in enumerate(rows):
    for i,im in enumerate(r): W.paste(im,(i*S,j*S))
W.save(out)
