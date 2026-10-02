"""Side-by-side renders of Daxter glbs (face close-up, body front/side/back), game eyes added. Usage: cmp16_dax.py OUT.png a.glb b.glb ..."""
import sys,os,numpy as np
from gl import load; from rast import *; import realeye
from skel import R
out=sys.argv[1]; files=sys.argv[2:]; S=int(os.environ.get('CMP_SIZE',420))
rows=[]
for f in files:
    row=[]
    g,pr,_=load(f); tx=textures(g); realeye.add(pr,tx,'dax')
    for d in pr: d.setdefault('N',np.tile([0,0,1.0],(len(d['P']),1)))
    for ang,lo,hi in ((0,(-0.32,0.82),(0.32,1.5)),(35,(-0.32,0.82),(0.32,1.5)),(0,(-0.62,-0.45),(0.62,1.5)),(90,(-0.62,-0.45),(0.62,1.5)),(180,(-0.62,-0.45),(0.62,1.5))):
        M=R((0,1,0),ang); c=np.array([0,1.0,0.0])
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
