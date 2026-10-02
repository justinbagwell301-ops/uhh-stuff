import sys,numpy as np
from gl import load; from rast import *; import realeye
from skel import R, globals_, apply
f=sys.argv[1]; out=sys.argv[2]
g,pr,_=load(f); tx=textures(g); realeye.add(pr,tx,'jak')
def shot(rot,lo,hi,size,yaw=0,tilt=0,c=(0,1.6,0)):
    G=globals_(rot)
    M=R((0,1,0),yaw)@R((1,0,0),tilt); c=np.array(c)
    for d in pr:
        J=d.get('J'); W=d.get('W')
        P=apply(d['P'],J,W,G) if J is not None and len(J) and J.shape[1]==4 else d['P']
        d['Q']=(P-c)@M.T+c
        N=d['N'] if 'N' in d else np.tile([0,0,1.0],(len(d['P']),1))
        d['NQ']=N@M.T
    return render(pr,tx,'front',lo,hi,size,'Q',smooth=True,nkey='NQ')[0]
idle={'Rarm':R((0,0,1),68),'Larm':R((0,0,1),-68),'Rforarm':R((0,1,0),-15),'Lforarm':R((0,1,0),15)}
ims=[shot(idle,(-0.9,-0.05),(0.9,3.35),560),shot(idle,(-0.9,-0.05),(0.9,3.35),560,yaw=35),
     shot(idle,(-0.32,2.12),(0.32,2.72),560,tilt=-8,c=(0,2.42,0.15)),shot(idle,(-0.32,2.12),(0.32,2.72),560,yaw=35,tilt=-5,c=(0,2.42,0.15))]
H=max(i.height for i in ims); ims=[i.resize((int(i.width*H/i.height),H)) for i in ims]
S=Image.new('RGB',(sum(i.width for i in ims),H)); x=0
for i in ims: S.paste(i,(x,0)); x+=i.width
S.save(out); print(S.size)
