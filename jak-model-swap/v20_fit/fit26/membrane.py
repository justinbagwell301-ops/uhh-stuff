"""Triangles that stretch across the mouth opening when the jaw drops get their UVs moved onto a dark patch."""
import numpy as np, sys, cv2
sys.path.insert(0,'/home/user/work/py'); sys.path.insert(0,'/home/user/work/fit26')
import glb, mouthfix, atlas
from headmesh import Head
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt
def run(tag, N=2048):
    sp=np.load(f'/home/user/work/bake/split_{tag}.npz'); Vh,Fh=sp['Vh'],sp['Fh']; nh=len(Fh)
    UV=np.load(f'/home/user/work/bake/uv_{tag}.npy')
    J,B,P=glb.prims('/home/user/work/v26base.glb'); h=Head(P); w=np.load('/home/user/work/fit26/out/mouthw.npy')
    d,i=cKDTree(h.V).query(Vh); wv=np.where(d<1e-4,w[i],0.0)
    # triangles that stretch when the jaw opens (posed with the mouth bone at 20 degrees)
    sys.path.insert(0,'/home/user/uhh-stuff/jak-model-swap/tools'); import skel
    G=skel.globals_({'mouth':skel.R((1,0,0),20)})
    jt=np.zeros((len(Vh),4),np.uint8); wt=np.zeros((len(Vh),4),np.float32)
    jt[:,0]=mouthfix.MOUTH; jt[:,1]=mouthfix.NECKB; wt[:,0]=wv; wt[:,1]=1-wv
    Vp=skel.apply(Vh.astype(float),jt,wt,skel.globals_({}))
    Vo=skel.apply(Vh.astype(float),jt,wt,G)
    def area(V): T=V[Fh]; return np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1)/2
    ratio=area(Vo)/np.maximum(area(Vp),1e-12)
    c=Vh[Fh].mean(1)
    _,fzc=mouthfix.classify(Vh,Fh,c,margin=0.0)
    hidden=np.nan_to_num(c[:,2]-fzc,nan=0.0)<-0.0012          # behind the visible lip surface at rest
    a0=area(Vp); big=np.median(a0[(np.abs(c[:,0])<0.06)&(np.abs(c[:,1]-2.32)<0.03)&(c[:,2]>0.28)])
    sliver=a0<0.35*big
    T=Vp[Fh]; fn=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); fn/=np.linalg.norm(fn,axis=1,keepdims=True)+1e-12
    edgeon=np.abs(fn[:,1])>0.45                       # lip faces that are seen edge-on from the front (top of the lower lip, underside of the upper)
    import os
    vf=f'/home/user/work/fit26/out/vis_{tag}.npz'
    if os.path.exists(vf):        # rendered visibility: triangles that appear (or grow a lot) when the mouth opens
        vs=np.load(vf); grow=vs['opened']>2.5*vs['rest']+3
        print('  rendered: triangles that open up',int(grow.sum()))
        restvis=vs['rest']>3
        hidden=((hidden&(np.abs(c[:,0])<0.044))|grow)&~restvis; sliver=sliver&grow&~restvis; edgeon=edgeon&grow&~restvis
    mem=(ratio>2.5)&(hidden|sliver|edgeon)&(np.abs(c[:,0])<0.075)&(c[:,1]>2.27)&(c[:,1]<2.36)&(c[:,2]>0.15)
    print('  candidates',int((ratio>2.5).sum()),'hidden',int((ratio>2.5)&hidden).sum() if False else int(((ratio>2.5)&hidden).sum()),'slivers',int(((ratio>2.5)&sliver&~hidden).sum()))
    # empty spot in the atlas
    tid=np.full((N,N),-1,np.int32); Pp=UV*N; Pp[...,1]=N-Pp[...,1]
    for t in range(len(UV)): cv2.fillConvexPoly(tid,np.round(Pp[t]*16).astype(np.int32),int(t),shift=4)
    dist=distance_transform_edt(tid<0); dist[:48,:]=0; dist[-48:,:]=0; dist[:,:48]=0; dist[:,-48:]=0
    py,px=np.unravel_index(np.argmax(dist),dist.shape)
    u=(px+0.5)/N; v=1-(py+0.5)/N
    UV2=UV.copy(); UV2[np.where(mem)[0]]=np.array([u,v])
    np.save(f'/home/user/work/bake/uv_{tag}m.npy',UV2)
    np.save(f'/home/user/work/bake/patch_{tag}.npy',np.array([px,py,dist[py,px]]))
    print(tag,'membrane triangles',int(mem.sum()),'patch at',px,py,'free radius',round(float(dist[py,px]),1))
if __name__=='__main__':
    run(sys.argv[1])
