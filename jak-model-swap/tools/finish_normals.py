"""Final shading pass: smooth normals on Jak's head skin; eyelids and lash take the skin's normals so they light the same."""
import json,struct,sys,numpy as np
from scipy.spatial import cKDTree
from gl import load
from writer import write
from subdiv import smooth_normals
SRC,OUT=sys.argv[1],sys.argv[2]
g,pr,_=load(SRC); raw=open(SRC,'rb').read(); l=struct.unpack('<I',raw[12:16])[0]; sj=json.loads(raw[20:20+l]); blob=g.binary_blob()
names=[m.name for m in g.materials]
H=pr[names.index('Material__79')]
head=H['P'][:,1]>1.9
N=smooth_normals(H['P'].astype(float),H['I']); ok=np.linalg.norm(N,axis=1)>0.5
H['N']=np.where((head&ok)[:,None],N,H['N'])
usedv=np.zeros(len(H['P']),bool); usedv[np.unique(H['I'])]=True
fr=head&usedv&ok&(H['P'][:,2]>0.15)
t=cKDTree(H['P'][fr]); FN=H['N'][fr]
for nm in [n for n in ('EyeMask','EyeLash') if n in names]:
    d=pr[names.index(nm)]; dist,idx=t.query(d['P'],k=8)
    w=1/np.maximum(dist,1e-4)**2; n=(FN[idx]*w[:,:,None]).sum(1); nn=np.linalg.norm(n,axis=1,keepdims=True); d['N']=np.where(nn>1e-6,n/np.maximum(nn,1e-9),[0,0,1.0]); assert np.isfinite(d['N']).all()
for d in pr:
    if 'N' not in d: d['N']=np.tile([0,0,1.0],(len(d['P']),1))
print('wrote',OUT,write(sj,blob,pr,OUT,sj['asset'].get('generator','')))
