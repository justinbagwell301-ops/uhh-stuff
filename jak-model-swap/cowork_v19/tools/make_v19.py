import numpy as np, sys
sys.path.insert(0,'/root/w2/src')
from glbio import read, write
from lowface import field3, smooth_normals, V19
src,dst=sys.argv[1:3]
a=[float(x) for x in sys.argv[3].split(',')] if len(sys.argv)>3 else V19
J,BIN,acc,put=read(src)
mx=0
for pr in J['meshes'][0]['primitives']:
    name=J['materials'][pr['material']]['name']
    at=pr['attributes']; P=acc(at['POSITION']).astype(float); N=acc(at['NORMAL']).astype(float); I=acc(pr['indices']).reshape(-1,3).astype(np.int64)
    if name=='Material__79': sel=P[:,1]>1.5            # our head skin (template legs untouched)
    elif name=='Material__72': sel=P[:,1]>2.32          # our sideburn locks
    elif name=='Material__78': sel=np.ones(len(P),bool) # teeth
    else: continue
    d=field3(P,a); d[~sel]=0; P2=P+d; mx=max(mx,np.abs(d).max())
    N2=smooth_normals(P2,I)
    moved_tri=np.any(np.abs(d[I]).sum(2)>0,1)
    upd=np.zeros(len(P),bool); upd[np.unique(I[moved_tri])]=True; upd&=sel
    N[upd]=N2[upd]
    put(at['POSITION'],P2.astype(np.float32)); put(at['NORMAL'],N.astype(np.float32))
    print(name,'moved verts',int((np.abs(d).sum(1)>0).sum()),'normals updated',int(upd.sum()))
write(dst,J,BIN,generator='JDJak V19: V41 head + lower face fitted to the PS3 video, on jak-model-swap v17 rig')
print('max move %.1f mm'%(mx*1000))
