"""Mouth opening like the Jak 2/3 launcher renders: the lips part cleanly at the lip line (upper lip + mouth
roof stay on the head, lower lip + mouth floor follow the jaw bone), the corners stretch smoothly, and the
inside of the mouth is dark."""
import numpy as np, sys
sys.path.insert(0,'/home/user/work/py'); sys.path.insert(0,'/home/user/uhh-stuff/jak-model-swap/tools')
import skel
from eyelid import raycast
MOUTH=skel.J['mouth']; NECKB=skel.J['neckB']
REG=dict(x=0.08, y0=2.265, y1=2.38, z=0.15)
def ss(x,a,b):
    t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def region(X): return (np.abs(X[:,0])<REG['x'])&(X[:,1]>REG['y0'])&(X[:,1]<REG['y1'])&(X[:,2]>REG['z'])
def front_z(V,F,Q):
    T=V[F]; tm=(np.abs(T[:,:,0]).min(1)<REG['x']+0.02)&(T[:,:,1].max(1)>REG['y0']-0.01)&(T[:,:,1].min(1)<REG['y1']+0.01)&(T[:,:,2].max(1)>REG['z'])
    return raycast(T[tm],Q[:,0],Q[:,1])
def classify(V,F,Q=None,margin=0.003):
    """interior (behind the lip surface) mask for points Q (default: vertices V) in the mouth region"""
    Q=V if Q is None else Q; r=region(Q); out=np.zeros(len(Q),bool); fz=np.full(len(Q),np.nan)
    i=np.where(r)[0]; z=front_z(V,F,Q[i]); fz[i]=z; out[i]=Q[i,2]<z-margin
    return out,fz
def seam(V,F,inner):
    """lip-line height per x and corner half-width, from the interior vertices nearest the front"""
    q=V[inner]; xs=np.linspace(-0.07,0.07,57); ys=np.full(len(xs),np.nan); fz=front_z(V,F,q)
    near=q[:,2]>fz-0.012
    for k,x in enumerate(xs):
        m=near&(np.abs(q[:,0]-x)<0.004)
        if m.sum()>2: ys[k]=np.median(q[m,1])
    ok=~np.isnan(ys); xc=np.abs(xs[ok]).max()
    return xs[ok],ys[ok],xc
def mouth_bag(V,F,inner,fz=None):
    """interior vertices connected (through interior vertices) to the lip seam: the mouth cavity only, not the nostrils"""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    n=len(V); E=np.r_[F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]; m=inner[E[:,0]]&inner[E[:,1]]; E=E[m]
    A=sp.coo_matrix((np.ones(len(E)),(E[:,0],E[:,1])),shape=(n,n))
    nc,lab=connected_components(A,directed=False)
    if fz is None: _,fz=classify(V,F)
    seed=inner&(np.abs(V[:,1]-2.32)<0.008)&(np.abs(V[:,0])<0.03)&(V[:,2]>fz-0.012)
    keep=np.unique(lab[seed]); bag=inner&np.isin(lab,keep)
    return bag
def new_weights(V,F,N,w_old):
    inner,fz0=classify(V,F); inner=mouth_bag(V,F,inner,fz0); xs,ys,xc=seam(V,F,inner)
    ax=np.abs(V[:,0]); core=1-ss(ax,0.012,xc+0.002)        # oval opening: tallest in the middle, closing toward the corners
    w=w_old.copy(); r=region(V)
    ysx=np.interp(V[:,0],xs,ys)
    # front surface: below the lip line -> jaw, above -> head, sharp in the middle, softer to the corners
    fr=r&~inner
    below=fr&(V[:,1]<ysx+0.0005); above=fr&(V[:,1]>=ysx+0.0005)
    w[below]=np.maximum(w_old[below],core[below]*(1-ss(ysx[below]-V[below,1],0.03,0.06))+ (1-core[below])*w_old[below])
    w[above]=w_old[above]*(1-core[above])
    # inside: roof (faces down) -> head, floor (faces up) -> jaw, back wall split by height
    ii=np.where(r&inner)[0]; ny=N[ii,1]
    wy=ss(-(V[ii,1]-ysx[ii]),-0.012,0.012)
    wi=np.where(ny<-0.35,0.0,np.where(ny>0.35,1.0,wy))
    w[ii]=wi
    # relax the inside a little (no jagged tears), front lip edges stay as set
    import scipy.sparse as sp
    n=len(V); E=np.r_[F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]
    A=sp.coo_matrix((np.ones(len(E)*2),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(n,n)).tocsr(); A.data[:]=1
    deg=np.maximum(np.asarray(A.sum(1)).ravel(),1)
    deep=np.zeros(n,bool); deep[ii]=True; deep&=V[:,2]<fz0-0.012
    for _ in range(10):
        avg=(A@w)/deg; w[deep]=0.5*w[deep]+0.5*avg[deep]
    # corners: smooth the weight field on the front surface beyond the middle of the mouth
    cz=fr&(ax>xc-0.02)&(ax<xc+0.03)&(np.abs(V[:,1]-ysx)<0.03)
    for _ in range(10):
        avg=(A@w)/deg; w[cz]=0.5*w[cz]+0.5*avg[cz]
    return np.clip(w,0,1), dict(xc=xc, n_inner=int(inner.sum()), seam_y_mid=float(np.interp(0,xs,ys)), bag=inner)
def apply_to_prim(jt,wt,wm_new):
    """set the mouth-joint weight per vertex to wm_new, rescaling the other joints"""
    jt=jt.copy(); wt=wt.astype(np.float64).copy()
    for i in range(len(jt)):
        k=np.where(jt[i]==MOUTH)[0]
        if len(k): k=k[0]
        else:
            if wm_new[i]<1e-4: continue
            free=np.where(wt[i]<=1e-6)[0]
            k=free[0] if len(free) else np.argmin(wt[i]); jt[i,k]=MOUTH; wt[i,k]=0
        rest=[q for q in range(4) if q!=k and wt[i,q]>1e-6]
        s=wt[i,rest].sum() if rest else 0.0
        wt[i,k]=wm_new[i]
        if rest and s>0: wt[i,rest]*= (1-wm_new[i])/s
        elif wm_new[i]<1:
            q=[q for q in range(4) if q!=k][0]; jt[i,q]=NECKB; wt[i,q]=1-wm_new[i]
    wt/=wt.sum(1,keepdims=True); return jt,wt.astype(np.float32)
