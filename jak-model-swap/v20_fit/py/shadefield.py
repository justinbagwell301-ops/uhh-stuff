# Smooth, mirror-symmetric shading field (relative to cheek brightness) from the PS3 bake, defined on head+eyelid vertices.
import numpy as np, cv2
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
def field(bakefile, mfile, swfile, split, aofile, radius=0.012, lref=146.0, gamma=0.7, lo=0.45):
    d=np.load(bakefile); m=np.load(mfile); sw=np.load(swfile); sp=np.load(split); ao=np.load(aofile)
    V=np.r_[sp['Vh'],sp['Ve']]; F=np.r_[sp['Fh'],sp['Fe']+len(sp['Vh'])]
    X=d['X']
    hsv=cv2.cvtColor(np.clip(m,0,255).astype(np.uint8).reshape(-1,1,3),cv2.COLOR_BGR2HSV).reshape(-1,3).astype(int)
    skin=(hsv[:,0]>=2)&(hsv[:,0]<=26)&(hsv[:,1]>40)&(~d['is_eye'])
    L=m.mean(1); w=np.where(skin,np.minimum(sw,5.0),0.0)
    kd=cKDTree(X[w>0]); Lw=L[w>0]; ww=w[w>0]
    # per-vertex weighted mean of texel luminance (both the vertex and its mirror)
    Lv=np.zeros(len(V)); Wv=np.zeros(len(V))
    for sgn in (1,-1):
        Q=V*[sgn,1,1]
        nb=kd.query_ball_point(Q,radius)
        for i,ii in enumerate(nb):
            if ii: 
                a=ww[ii]; Lv[i]+=(a*Lw[ii]).sum(); Wv[i]+=a.sum()
    known=Wv>20
    Lv=np.where(known,Lv/np.maximum(Wv,1e-9),0)
    # fill unknown by harmonic interpolation on the mesh, prior from AO
    n=len(V); E=np.r_[F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]
    A=coo_matrix((np.ones(len(E)*2),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(n,n)).tocsr(); A.data[:]=1
    deg=np.asarray(A.sum(1)).ravel(); Lap=diags(deg)-A
    prior=lref*(0.45+0.6*ao['ao'])            # weak prior where nothing is seen
    lam=np.where(known,10.0,0.02)
    S=spsolve((Lap+diags(lam)).tocsc(),lam*np.where(known,Lv,prior))
    # light smoothing of the known values too
    for _ in range(10): S=0.5*S+0.5*(A@S)/np.maximum(deg,1)
    rel=np.clip(S/lref,lo,1.08)**gamma
    ax=np.abs(V[:,0])
    def ssf(x,a,b):
        t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
    ear=ssf(ax,0.19,0.26)*ssf(V[:,1],2.38,2.45)          # ears move in the video: keep them lit
    rel=rel*(1-ear)+0.95*ear
    fh=ssf(V[:,1],2.52,2.58)*ssf(V[:,2],0.15,0.25)         # forehead strip under the goggle band
    rel=np.maximum(rel,0.78*fh+rel*(1-fh)*0)+0*fh if False else np.where(fh>0,np.maximum(rel,0.78*fh+rel*(1-fh)),rel)
    back=ssf(-V[:,2],0.0,0.08)*ssf(V[:,1],2.25,2.35)
    rel=np.where(back>0,np.maximum(rel,0.85*back+rel*(1-back)),rel)
    return rel, known
