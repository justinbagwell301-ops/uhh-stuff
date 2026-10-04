# per-vertex ambient occlusion + sky visibility for the head/eyelid mesh, using Blender's BVH
import numpy as np, sys
sys.path.insert(0,'/home/user/work/py')
import glb
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
def occluders(model):
    J,B,P=glb.prims(model); V=[];F=[];o=0
    for p in P:
        X=p['POSITION'].astype(float)
        if X[:,1].max()<1.8: continue
        V.append(X); F.append(p['I']+o); o+=len(X)
    return np.vstack(V), np.vstack(F)
def hemi(n, k, rng):
    # cosine-weighted directions around normal n
    u1=rng.random(k); u2=rng.random(k); r=np.sqrt(u1); phi=2*np.pi*u2
    local=np.c_[r*np.cos(phi), r*np.sin(phi), np.sqrt(1-u1)]
    a=np.array([1.,0,0]) if abs(n[0])<0.9 else np.array([0,1.,0])
    t=np.cross(n,a); t/=np.linalg.norm(t); b=np.cross(n,t)
    return local[:,0:1]*t+local[:,1:2]*b+local[:,2:3]*n
def compute(model, pts, nrm, k=48, dist=0.25, seed=0):
    V,F=occluders(model)
    bvh=BVHTree.FromPolygons([Vector(v) for v in V],[tuple(int(i) for i in f) for f in F],epsilon=0.0)
    rng=np.random.default_rng(seed); ao=np.zeros(len(pts)); sky=np.zeros(len(pts))
    for i,(p,n) in enumerate(zip(pts,nrm)):
        D=hemi(n,k,rng); o=Vector(p+n*0.0015); free=0; up=0
        for d in D:
            hit=bvh.ray_cast(o,Vector(d),dist)
            if hit[0] is None:
                free+=1; up+=max(0.0,d[1])
        ao[i]=free/k; sky[i]=up/k
    return ao, sky
if __name__=='__main__':
    model,split,out=sys.argv[1:4]
    d=np.load(split)
    def vn(V,F):
        n=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]); N=np.zeros_like(V)
        for q in range(3): np.add.at(N,F[:,q],n)
        return N/np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-12)
    V=np.r_[d['Vh'],d['Ve']]; N=np.r_[vn(d['Vh'],d['Fh']),vn(d['Ve'],d['Fe'])]
    import time; t=time.time()
    ao,sky=compute(model,V,N)
    print('time',round(time.time()-t,1),'ao mean',ao.mean().round(3))
    np.savez(out,ao=ao,sky=sky)
