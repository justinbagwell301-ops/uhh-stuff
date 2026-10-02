import sys,numpy as np
from gl import load; from rast import *; import realeye
from skel import R, globals_, apply
out=sys.argv[1]; files=sys.argv[2:]
rows=[]
for f in files:
    row=[]
    for ang,tilt in ((0,-8),(35,-5),(80,0)):
        g,pr,_=load(f); tx=textures(g); realeye.add(pr,tx,'jak')
        M=R((0,1,0),ang)@R((1,0,0),tilt); c=np.array([0,2.42,0.15])
        for d in pr:
            d['Q']=(d['P']-c)@M.T+c
            d['NQ']=(d['N']@M.T) if 'N' in d else np.tile([0,0,1.0],(len(d['P']),1))@M.T
        row.append(render(pr,tx,'front',(-0.3,2.15),(0.3,2.7),330,'Q',smooth=True,nkey='NQ')[0])
    rows.append(row)
ref=[Image.open('lv/jak_crop.png').resize((330,int(330*760/960)))]+[Image.open('lv/t_%s.png'%t).crop((80,140,400,460)).resize((330,330)) for t in ('6.2','0.5')]
rows.append(ref)
W=max(sum(i.width for i in r) for r in rows); H=sum(max(i.height for i in r) for r in rows)
S=Image.new('RGB',(W,H)); y=0
for r in rows:
    x=0
    for i in r: S.paste(i,(x,y)); x+=i.width
    y+=max(i.height for i in r)
S.save(out)
