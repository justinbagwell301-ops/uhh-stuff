"""Per-vertex video colour samples for every head-rigid part, over all posed frames."""
import numpy as np, json, sys, cv2
sys.path.insert(0,'/home/user/work/py')
import glb
from scipy.ndimage import minimum_filter
def project(cam,X):
    R=np.array(cam['R']); t=np.array(cam['t']); Xc=X@R.T+t
    return np.c_[cam['f']*Xc[:,0]/Xc[:,2]+cam['W']/2,cam['f']*Xc[:,1]/Xc[:,2]+cam['H']/2],Xc[:,2]
def surface_points(P, spacing=0.0015, rng=np.random.default_rng(0)):
    out=[]
    for p in P:
        X=p['POSITION'].astype(float); I=p['I']
        if X[:,1].max()<1.9: continue
        T=X[I]; A=np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1)/2
        n=np.maximum(1,np.round(A/spacing**2)).astype(int); idx=np.repeat(np.arange(len(T)),n)
        r1=rng.random(len(idx)); r2=rng.random(len(idx)); s=np.sqrt(r1)
        out.append((1-s)[:,None]*T[idx,0]+(s*(1-r2))[:,None]*T[idx,1]+(s*r2)[:,None]*T[idx,2])
    return np.concatenate(out)
def vnorm(X,I):
    n=np.cross(X[I[:,1]]-X[I[:,0]],X[I[:,2]]-X[I[:,0]]); N=np.zeros_like(X)
    for k in range(3): np.add.at(N,I[:,k],n)
    return N/np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-12)
def run(model, poses, frame_png, mats, tol=0.006):
    J,B,P=glb.prims(model); occ=surface_points(P)
    sel=[p for p in P if p['mat'] in mats]
    X=np.concatenate([p['POSITION'] for p in sel]).astype(float)
    N=np.concatenate([vnorm(p['POSITION'].astype(float),p['I']) for p in sel])
    owner=np.concatenate([np.full(len(p['POSITION']),i) for i,p in enumerate(sel)])
    cols=[]; ws=[]
    for k,cam in poses.items():
        img=cv2.imread(frame_png%int(k)); W,H=cam['W'],cam['H']
        uv,z=project(cam,X); uo,zo=project(cam,occ)
        zb=np.full((H,W),np.inf); iu=np.round(uo[:,0]).astype(int); iv=np.round(uo[:,1]).astype(int); ok=(iu>=0)&(iu<W)&(iv>=0)&(iv<H)
        np.minimum.at(zb,(iv[ok],iu[ok]),zo[ok]); zb=minimum_filter(zb,3)
        iu=np.clip(np.round(uv[:,0]).astype(int),0,W-1); iv=np.clip(np.round(uv[:,1]).astype(int),0,H-1)
        inb=(uv[:,0]>=0)&(uv[:,0]<W)&(uv[:,1]>=0)&(uv[:,1]<H)
        vis=inb&(z<=zb[iv,iu]+tol)
        R=np.array(cam['R']); C=-R.T@np.array(cam['t']); dv=C-X; dv/=np.linalg.norm(dv,axis=1,keepdims=True)
        cos=(N*dv).sum(1); w=np.clip((np.abs(cos)-0.25)/0.75,0,1)*vis
        # edge: avoid pixels next to a big depth jump (silhouettes)
        zmax=-minimum_filter(-np.where(np.isinf(zb),1e9,zb),7); near_edge=zmax[iv,iu]>z+0.05; w=w*np.where(near_edge,0.1,1)
        c=img[iv,iu][:,::-1].astype(np.float32)
        cols.append(c); ws.append(w.astype(np.float32))
    return dict(X=X,N=N,owner=owner,mats=[p['mat'] for p in sel],cols=np.array(cols),ws=np.array(ws),frames=list(poses))
