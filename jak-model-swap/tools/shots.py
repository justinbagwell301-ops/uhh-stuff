import sys,numpy as np
from gl import load; from rast import *; from skel import *
f=sys.argv[1]; out=sys.argv[2]
g,pr,_=load(f); tx=textures(g)
def pose(rot):
    G=globals_(rot)
    for d in pr: d['Q']=apply(d['P'],d['J'],d['W'],G)
lo,hi=(-0.25,2.2),(0.25,2.65)
row=[]
pose({}); row+= [render(pr,tx,'front',lo,hi,400,'Q')[0], render(pr,tx,'right',(-0.42,2.2),(0.42,2.65),400,'Q')[0]]
pose({'mouth':R((1,0,0),20),'browL':R((0,0,1),8),'browR':R((0,0,1),-8)})
row+= [render(pr,tx,'front',lo,hi,400,'Q')[0], render(pr,tx,'right',(-0.42,2.2),(0.42,2.65),400,'Q')[0]]
row2=[]
for sw in (0,35,-35):
    pose({'Rshould':R((0,0,1),12),'Rarm':R((0,0,1),60)@R((1,0,0),sw),'Lshould':R((0,0,1),-12),'Larm':R((0,0,1),-60)@R((1,0,0),-sw)})
    row2.append(render(pr,tx,'right',(-0.45,1.6),(0.45,2.4),400,'Q')[0])
row2.append(render(pr,tx,'front',(-0.6,1.5),(0.6,2.5),400,'Q')[0])
W=max(sum(i.width for i in row),sum(i.width for i in row2)); Hh=max(i.height for i in row)+max(i.height for i in row2)
S=Image.new('RGB',(W,Hh),(20,20,20)); x=0
for i in row: S.paste(i,(x,0)); x+=i.width
x=0; y=max(i.height for i in row)
for i in row2: S.paste(i,(x,y)); x+=i.width
S.save(out)
