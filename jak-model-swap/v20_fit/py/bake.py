# Bake the PS3 video onto the head atlas through the tracked cameras.
import numpy as np, cv2, json, sys, os
sys.path.insert(0,'/home/user/work/py')
import glb, atlas
from scipy.ndimage import minimum_filter, maximum_filter

def vnormals(V,F):
    n=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]); N=np.zeros_like(V)
    for k in range(3): np.add.at(N,F[:,k],n)
    return N/np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-12)

def sample_img(img, uv):
    H,W=img.shape[:2]; x=(uv[:,0]%1.0)*W-0.5; y=(uv[:,1]%1.0)*H-0.5
    return remap_pts(img,x,y,cv2.BORDER_WRAP)

def remap_pts(img,x,y,border=cv2.BORDER_REPLICATE):
    n=len(x); w=1024; h=(n+w-1)//w; pad=h*w-n
    mx=np.r_[x,np.zeros(pad)].astype(np.float32).reshape(h,w); my=np.r_[y,np.zeros(pad)].astype(np.float32).reshape(h,w)
    out=cv2.remap(img,mx,my,cv2.INTER_LINEAR,borderMode=border)
    return out.reshape(h*w,-1)[:n]

def surface_samples(P, spacing, rng):
    out=[]
    for p in P:
        X=p['POSITION'].astype(float); I=p['I']
        if X[:,1].max()<1.85: continue
        T=X[I]; A=np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1)/2
        n=np.random.default_rng(0).poisson(A/spacing**2)
        idx=np.repeat(np.arange(len(T)),n); r1=rng.random(len(idx)); r2=rng.random(len(idx))
        s=np.sqrt(r1); b0=1-s; b1=s*(1-r2); b2=s*r2
        out.append(b0[:,None]*T[idx,0]+b1[:,None]*T[idx,1]+b2[:,None]*T[idx,2])
    return np.concatenate(out)

def setup(model, split, uvfile, N):
    J,BIN,P=glb.prims(model); d=np.load(split); UV=np.load(uvfile)
    Vh,Fh,Ve,Fe=d['Vh'],d['Fh'],d['Ve'],d['Fe']
    V=np.r_[Vh,Ve]; F=np.r_[Fh,Fe+len(Vh)]; nh=len(Fh)
    Nv=np.r_[vnormals(Vh,Fh),vnormals(Ve,Fe)]
    ph=[q for q in P if q['mat']=='Material__79'][0]; pe=[q for q in P if q['mat']=='EyeMask'][0]
    oldUV=np.r_[ph['TEXCOORD_0'][d['head_corner_orig']], pe['TEXCOORD_0'][d['eye_corner_orig']]]
    ys,xs,t,B,inside=atlas.rasterize(UV,N)
    X=(B[:,:,None]*V[F[t]]).sum(1); Nn=(B[:,:,None]*Nv[F[t]]).sum(1); Nn/=np.maximum(np.linalg.norm(Nn,axis=1,keepdims=True),1e-9); Nn=np.nan_to_num(Nn)
    ou=(B[:,:,None]*oldUV[t]).sum(1)
    imh=glb.image(J,BIN,'Material__79'); ime=glb.image(J,BIN,'EyeMask')
    fb=np.where((t<nh)[:,None], sample_img(imh,ou), sample_img(ime,ou))
    return dict(J=J,BIN=BIN,P=P,ys=ys,xs=xs,t=t,B=B,F=F,X=X,N=Nn,fallback=fb,is_eye=t>=nh,N_=N)

def project(cam, X):
    R=np.array(cam['R']); t=np.array(cam['t']); Xc=X@R.T+t
    u=cam['f']*Xc[:,0]/Xc[:,2]+cam.get('cx',cam['W']/2); v=cam['f']*Xc[:,1]/Xc[:,2]+cam.get('cy',cam['H']/2)
    return u,v,Xc[:,2]

def frame_samples(cam, img, S, occ, tol=0.006, rad=3):
    X=S['X']; u,v,z=project(cam,X)
    uo,vo,zo=project(cam,occ)
    allu=np.r_[u,uo]; allv=np.r_[v,vo]; allz=np.r_[z,zo]
    H,W=img.shape[:2]
    x0=int(max(0,np.floor(u.min())-10)); y0=int(max(0,np.floor(v.min())-10)); x1=int(min(W,np.ceil(u.max())+10)); y1=int(min(H,np.ceil(v.max())+10))
    zb=np.full((y1-y0,x1-x0),np.inf)
    iu=np.round(allu).astype(int)-x0; iv=np.round(allv).astype(int)-y0
    ok=(iu>=0)&(iv>=0)&(iu<x1-x0)&(iv<y1-y0)
    np.minimum.at(zb,(iv[ok],iu[ok]),allz[ok])
    zf=minimum_filter(zb,3)                          # fill splat holes (conservative)
    znear=minimum_filter(zb,2*rad+1)                 # nearby occluders
    zfar=maximum_filter(np.where(np.isinf(zb),1e9,zb),2*rad+1)
    iu=np.round(u).astype(int)-x0; iv=np.round(v).astype(int)-y0
    inb=(iu>=0)&(iv>=0)&(iu<x1-x0)&(iv<y1-y0)
    iu=np.clip(iu,0,x1-x0-1); iv=np.clip(iv,0,y1-y0-1)
    vis=inb&(z<=zf[iv,iu]+tol)
    R=np.array(cam['R']); C=-R.T@np.array(cam['t']); dv=C-X; dv/=np.linalg.norm(dv,axis=1,keepdims=True)
    cos=(S['N']*dv).sum(1)
    w=np.clip((cos-0.2)/0.8,0,1)**2
    near_occ=znear[iv,iu]<z-tol*2         # something in front within rad px -> boundary
    near_bg=zfar[iv,iu]>1e8               # background within rad px -> silhouette
    w=w*np.where(near_occ,0.15,1)*np.where(near_bg,0.1,1)*vis
    col=remap_pts(img,u,v)
    return col.astype(np.uint8), w.astype(np.float32)
