"""Soften Jak's jawline: round the shelf/crease where the widened jaw meets the neck, and fill the groove under it.

Why: widening the lower face (face_egg.py) leaves the jaw as a bulge that sits proud of the neck, with a hard diagonal crease from under the ear to the chin.
From the front it is fine, but in the three-quarter and side views it reads as a strong jawline. The reference (the PS3 collection model) has the jaw flowing
into the neck with no step. This does a local relaxation (a plain Laplacian flow, which rounds convex edges and fills concave grooves) over a band around the
jaw underside, weighted so that nothing at or above the mouth/cheek, the lips, the neck cut, the ears and the eyelids move.

    python3 jaw_soften.py IN.glb OUT.glb [--iters 40] [--lam 0.5] [--chin 0.5]

--chin scales the weight on the chin front (|x|<0.1, z>0.28) so the chin is softened less than the jaw sides (0..1).
Normals are recomputed afterwards like smooth_face.py (the eyelids copy the nearest skin normal).
"""
import json,struct,sys,numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
from gl import load
from writer import write
from subdiv import smooth_normals
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def opt(k,d): return type(d)(sys.argv[sys.argv.index(k)+1]) if k in sys.argv else d
def band(Q,chin=0.5):
    x,y,z=Q[:,0],Q[:,1],Q[:,2]; ax=np.abs(x)
    w=ss(2.10,2.15,y)*(1-ss(2.255,2.305,y))                       # jaw underside and the lower cheek, not the mouth
    w*=ss(-0.16,-0.03,z)                                           # front of the head; the back of the neck stays
    w*=1-ss(0.24,0.34,ax)                                          # not out to the ears/hair
    rl=np.sqrt((ax/0.085)**2+((y-2.322)/0.032)**2); w*=0.2+0.8*ss(0.9,1.6,rl)    # lips
    ch=(ax<0.10)&(z>0.28); w=np.where(ch,w*chin,w)                 # chin front: softened less
    return w
def run(SRC,OUT,iters=40,lam=0.5,chin=0.5):
    g,pr,_=load(SRC); raw=open(SRC,'rb').read(); l=struct.unpack('<I',raw[12:16])[0]; sj=json.loads(raw[20:20+l]); blob=g.binary_blob()
    names=[m.name for m in g.materials]; H=pr[names.index('Material__79')]; P=H['P'].astype(float); I=H['I']
    head=(P[I][:,:,1]>1.9).all(1)
    key=np.round(P/1e-5).astype(np.int64); _,first,inv=np.unique(key,axis=0,return_index=True,return_inverse=True); inv=inv.ravel()
    Q=P[first].astype(float); n=len(Q); F=inv[I[head]]
    E=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]); ek=E.min(1).astype(np.int64)*n+E.max(1); u,cnt=np.unique(ek,return_counts=True)
    ul,uh=u//n,u%n; fixed=np.zeros(n,bool); bad=cnt!=2; fixed[ul[bad]]=True; fixed[uh[bad]]=True
    A=sp.coo_matrix((np.ones(len(u)),(ul,uh)),shape=(n,n)); A=(A+A.T).tocsr(); deg=np.asarray(A.sum(1)).ravel()
    w=band(Q,chin); w[fixed|(deg==0)]=0; Qn=Q.copy()
    for _ in range(iters): Qn+=(lam*w)[:,None]*((A@Qn)/np.maximum(deg,1)[:,None]-Qn)
    inhead=np.zeros(n,bool); inhead[np.unique(F)]=True; sel=inhead[inv]; newP=P.copy(); newP[sel]=Qn[inv[sel]]
    mv=np.linalg.norm(newP-P,axis=1); print('jaw soften: moved max %.4f, mean(moved) %.4f, >0.005: %d'%(mv.max(),mv[mv>1e-6].mean() if (mv>1e-6).any() else 0,(mv>0.005).sum()))
    H['P']=newP.astype(np.float32)
    N=smooth_normals(H['P'].astype(float),H['I']); ok=np.linalg.norm(N,axis=1)>0.5
    hv=H['P'][:,1]>1.9; H['N']=np.where((hv&ok)[:,None],N,H['N'])
    used=np.zeros(len(H['P']),bool); used[np.unique(H['I'])]=True
    fr=hv&used&ok&(H['P'][:,2]>0.15); t=cKDTree(H['P'][fr]); FN=H['N'][fr]
    for nm in [x for x in ('EyeMask','EyeLash') if x in names]:
        d=pr[names.index(nm)]; dist,idx=t.query(d['P'],k=8); wt=1/np.maximum(dist,1e-4)**2; nn=(FN[idx]*wt[:,:,None]).sum(1); ln=np.linalg.norm(nn,axis=1,keepdims=True)
        d['N']=np.where(ln>1e-6,nn/np.maximum(ln,1e-9),[0,0,1.0])
    for d in pr:
        if 'N' not in d: d['N']=np.tile([0,0,1.0],(len(d['P']),1))
    print('wrote',OUT,write(sj,blob,pr,OUT,'jak-model-swap (jaw softened)'))
if __name__=='__main__':
    a=[x for x in sys.argv[1:] if not x.startswith('--')]
    run(a[0],a[1],opt('--iters',40),opt('--lam',0.5),opt('--chin',0.5))
