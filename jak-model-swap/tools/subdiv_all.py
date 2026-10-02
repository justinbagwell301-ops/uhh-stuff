"""Loop-subdivide every part of Jak: the head skin twice, everything else once."""
import json,struct,sys,numpy as np
from gl import load
from writer import write
from subdiv import loop_subdivide, smooth_normals
SRC,OUT=sys.argv[1],sys.argv[2]; HEADLV=int(sys.argv[3]) if len(sys.argv)>3 else 2; BODYLV=int(sys.argv[4]) if len(sys.argv)>4 else 1
g,pr,_=load(SRC); raw=open(SRC,'rb').read(); l=struct.unpack('<I',raw[12:16])[0]; sj=json.loads(raw[20:20+l]); blob=g.binary_blob()
names=[m.name for m in g.materials]
SKIP={'EyeMask','EyeLash','Material__78'}      # eyelids are rebuilt later; teeth are hidden
def sub(P,UV,J,W,I,n):
    for _ in range(n): P,UV,J,W,I=loop_subdivide(P.astype(float),UV,J,W,I)
    return P,UV,J,W,I
tot0=tot1=0
for d in pr:
    nm=names[d['mat']]; tot0+=len(d['I'])
    if nm in SKIP: tot1+=len(d['I']); continue
    if nm=='Material__79':
        head=(d['P'][d['I']][:,:,1]>1.9).all(1); parts=[(d['I'][head],HEADLV),(d['I'][~head],BODYLV)]
    else: parts=[(d['I'],BODYLV)]
    Ps,UVs,Js,Ws,Is,Ns=[],[],[],[],[],[]; off=0
    for I,n in parts:
        if not len(I): continue
        u=np.unique(I); rm=-np.ones(len(d['P']),int); rm[u]=np.arange(len(u))
        P,UV,J,W,II=sub(d['P'][u],d['UV'][u],d['J'][u],d['W'][u],rm[I],n)
        Ps.append(P); UVs.append(UV); Js.append(J); Ws.append(W); Is.append(II+off); Ns.append(smooth_normals(P,II)); off+=len(P)
    d['P']=np.vstack(Ps).astype(np.float32); d['UV']=np.vstack(UVs); d['J']=np.vstack(Js); d['W']=np.vstack(Ws).astype(np.float32)
    d['I']=np.vstack(Is); d['N']=np.vstack(Ns); tot1+=len(d['I'])
for d in pr:
    if 'N' not in d: d['N']=np.tile([0,0,1.0],(len(d['P']),1))
print('triangles',tot0,'->',tot1,'| vertices',sum(len(d['P']) for d in pr))
print('wrote',OUT,write(sj,blob,pr,OUT,'jak-model-swap v16 (high resolution)'))
