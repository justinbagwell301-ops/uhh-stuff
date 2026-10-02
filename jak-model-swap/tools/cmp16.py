"""Side-by-side renders of Jak glbs (face front/three-quarter + full body front/side), game eyes added. Usage: cmp16.py OUT.png a.glb b.glb ..."""
import sys,numpy as np
from gl import load; from rast import *; import realeye
from skel import R
out=sys.argv[1]; files=sys.argv[2:]; S=int(__import__('os').environ.get('CMP_SIZE',420))
rows=[]
for f in files:
    row=[]
    g,pr,_=load(f); tx=textures(g); realeye.add(pr,tx,'jak')
    for d in pr: d.setdefault('N',np.tile([0,0,1.0],(len(d['P']),1)))
    for ang,tilt,lo,hi in ((0,-8,(-0.3,2.15),(0.3,2.7)),(35,-5,(-0.3,2.15),(0.3,2.7)),(0,0,(-0.95,-0.05),(0.95,3.3)),(90,0,(-0.8,-0.05),(0.8,3.3))):
        M=R((0,1,0),ang)@R((1,0,0),tilt); c=np.array([0,2.42,0.15])
        for d in pr: d['Q']=(d['P']-c)@M.T+c; d['NQ']=d['N']@M.T
        row.append(render(pr,tx,'front',lo,hi,S,'Q',smooth=True,nkey='NQ')[0])
    rows.append(row)
W=max(sum(i.width for i in r) for r in rows); H=sum(max(i.height for i in r) for r in rows)
im=Image.new('RGB',(W,H),(20,20,20)); y=0
for r in rows:
    x=0
    for i in r: im.paste(i,(x,y)); x+=i.width
    y+=max(i.height for i in r)
im.save(out)
