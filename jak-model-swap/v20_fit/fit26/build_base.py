"""v26base.glb = v23 with the sculpted lower head (fit26/sculpt.py): positions, smooth normals,
and mouth-bone weights faded out down the new neck."""
import numpy as np, sys, json
sys.path.insert(0,'/home/user/work/py'); sys.path.insert(0,'/home/user/work/fit26'); sys.path.insert(0,'/home/user/uhh-stuff/jak-model-swap/tools')
import glb, skel, sculpt
from headmesh import Head
from glbrebuild2 import rebuild
def ss(x,a,b):
    t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def run(src, dst, V):
    J,B,P=glb.prims(src); h=Head(P); hp=P[h.pi]; inv=h.inv
    V0=h.V; D=V-V0; moved=np.linalg.norm(D,axis=1)>1e-6
    X=hp['POSITION'].astype(float)+D[inv]
    vn_new=h.vert_normals(V); vn_old=h.vert_normals(V0)
    N0=hp['NORMAL'].astype(float); mv=np.linalg.norm(D,axis=1)[inv]
    a=ss(mv,0.0005,0.004)[:,None]          # strongly moved: use the new smooth normal
    N=N0+(vn_new[inv]-vn_old[inv]); N/=np.linalg.norm(N,axis=1,keepdims=True)+1e-12
    N=(1-a)*N+a*vn_new[inv]; N/=np.linalg.norm(N,axis=1,keepdims=True)+1e-12
    jt=hp['JOINTS_0'].copy(); w=hp['WEIGHTS_0'].astype(float).copy()
    mi=skel.J['mouth']; nb=skel.J['neckB']
    ynew=X[:,1]; g=ss(ynew,2.13,2.23)                       # mouth influence fades out down the neck
    sel=np.linalg.norm(D[inv],axis=1)>0.003
    for i in np.where(sel)[0]:
        k=np.where(jt[i]==mi)[0]
        if not len(k) or w[i,k[0]]<=0: continue
        k=k[0]; old=w[i,k]; new=old*g[i]; rem=old-new; w[i,k]=new
        others=[q for q in range(4) if q!=k and w[i,q]>0]
        if others:
            s=w[i,others].sum(); w[i,others]+=rem*w[i,others]/s
        else:
            free=[q for q in range(4) if q!=k and w[i,q]==0][0]; jt[i,free]=nb; w[i,free]=rem
    w/=w.sum(1,keepdims=True)
    upd={h.pi:dict(POSITION=X.astype(np.float32),NORMAL=N.astype(np.float32),JOINTS_0=jt.astype(np.uint8),WEIGHTS_0=w.astype(np.float32))}
    rebuild(src,dst,upd)
    print('moved verts',moved.sum(),'max',np.abs(D).max().round(3),'mouth-weight changed on',int(sel.sum()),'prim verts')
if __name__=='__main__':
    V=np.load(sys.argv[3]) if len(sys.argv)>3 else np.load('/home/user/work/fit26/out/V_s4.npy')
    run(sys.argv[1],sys.argv[2],V)
