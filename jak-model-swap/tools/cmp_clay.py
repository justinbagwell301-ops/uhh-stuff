"""Textured + untextured ('clay') head renders of Jak glbs side by side. Usage: cmp_clay.py OUT.png a.glb b.glb ... (one row pair per file)"""
import sys,os,numpy as np
from gl import load; from rast import *; import realeye
from skel import R
out=sys.argv[1]; S=int(os.environ.get('CMP_SIZE',420)); rows=[]
for f in sys.argv[2:]:
    g,pr,_=load(f); tx=textures(g); realeye.add(pr,tx,'jak')
    clay=[np.full_like(t,1.0)*np.array([205,170,140],np.float32) for t in tx]
    for d in pr: d.setdefault('N',np.tile([0,0,1.0],(len(d['P']),1)))
    for T in (tx,clay):
        row=[]
        for ang,tilt in ((0,0),(40,-5),(90,0)):
            M=R((0,1,0),ang)@R((1,0,0),tilt); c=np.array([0,2.42,0.15])
            for d in pr: d['Q']=(d['P']-c)@M.T+c; d['NQ']=d['N']@M.T
            row.append(render(pr,T,'front',(-0.3,2.1),(0.3,2.75),S,'Q',smooth=True,nkey='NQ')[0])
        rows.append(row)
W=Image.new('RGB',(len(rows[0])*rows[0][0].width,len(rows)*rows[0][0].height))
for j,r in enumerate(rows):
    for i,im in enumerate(r): W.paste(im,(i*im.width,j*im.height))
W.save(out)
