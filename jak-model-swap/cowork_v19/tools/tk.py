"""Head-pose tracking of the PS3 video with the model's eye openings, lens rim and goggle cups."""
import numpy as np, cv2, sys, json
sys.path.insert(0,'/root/w2/src')
from glbio import read
from scipy.optimize import minimize
W,H=2172,1744; FOC=2000.0; S=0.5
def Rt(p):
    R,_=cv2.Rodrigues(np.asarray(p[:3],float)); return R,np.asarray(p[3:6],float)
def load_prims(path):
    J,BIN,acc,put=read(path); out={}
    for pr in J['meshes'][0]['primitives']:
        out[J['materials'][pr['material']]['name']]=dict(P=acc(pr['attributes']['POSITION']).astype(float),I=acc(pr['indices']).reshape(-1,3).astype(np.int64))
    return out
def boundary_edges(P,I):
    key=np.round(P/1e-5).astype(np.int64); _,inv=np.unique(key,axis=0,return_inverse=True); inv=inv.ravel()
    T=inv[I]; E=np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]); Fi=np.tile(np.arange(len(T)),3)
    Es=np.sort(E,1); k=Es[:,0]*10**7+Es[:,1]; u,idx,cnt=np.unique(k,return_index=True,return_counts=True); b=idx[cnt==1]
    rep=np.zeros((inv.max()+1,3)); rep[inv]=P
    fn=np.cross(P[I[:,1]]-P[I[:,0]],P[I[:,2]]-P[I[:,0]]); fn/=np.linalg.norm(fn,axis=1,keepdims=True)+1e-12
    return rep[E[b,0]],rep[E[b,1]],fn[Fi[b]]
def curves(glb):
    pr=load_prims(glb); out=[]
    eyes=[pr[k]['P'].mean(0) for k in ('Material__74','Material__75')]
    def add(name,tag,mask=None,step=0.004):
        a,b,n=boundary_edges(pr[name]['P'],pr[name]['I'])
        if mask is not None: m=mask((a+b)/2); a,b,n=a[m],b[m],n[m]
        L=np.linalg.norm(b-a,axis=1); k=np.maximum(1,np.ceil(L/step).astype(int))
        ti=np.repeat(np.arange(len(a)),k); s=(np.concatenate([np.arange(x) for x in k])+0.5)/np.repeat(k,k)
        out.append(np.c_[a[ti]+(b[ti]-a[ti])*s[:,None],n[ti],np.full(len(ti),tag)])
    add('Material__79',1,lambda M: np.min([np.linalg.norm((M-e)*[1,1,1.5],axis=1) for e in eyes],0)<0.075)
    add('Material__57',3); add('Material__55',4,step=0.006); add('Material__56',4)
    return np.concatenate(out), pr['Material__57']['P']
C,LENS3=curves('/root/w2/v19.glb')
WT=np.array([{1:2.0,3:1.0,4:0.6}[int(t)] for t in C[:,6]])
_c={}
def frame(v):
    if v in _c: return _c[v]
    im=cv2.imread(f'/root/w2/vf/v_{v:04d}.jpg')
    g=cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(3,3),0); e=cv2.Canny(g,25,70)
    lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB)
    for ch in (1,2): e|=cv2.Canny(cv2.GaussianBlur(lab[...,ch],(3,3),0),10,25)
    dt=cv2.distanceTransform((e==0).astype(np.uint8),cv2.DIST_L2,3)
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV).astype(np.float32); h,s,val=hsv[...,0]*2,hsv[...,1]/255,hsv[...,2]/255
    red=(((h<15)|(h>340))&(s>0.55)&(val>0.3)).astype(np.uint8)
    n,_,st,cen=cv2.connectedComponentsWithStats(red); blobs=[cen[i] for i in range(1,n) if st[i,4]>=25]
    _c[v]=(im,dt,blobs); return _c[v]
def project(X,p):
    R,t=Rt(p); Xc=X@R.T+t
    return np.stack([(FOC*Xc[:,0]/Xc[:,2]+W/2)*S,(FOC*Xc[:,1]/Xc[:,2]+H/2)*S],1),Xc,R
def visible(Nw,Xc,R,cull=0.35):
    nc=Nw@R.T; vd=Xc/np.linalg.norm(Xc,axis=1,keepdims=True); return ((nc*vd).sum(1)<cull)&(Xc[:,2]>0.05)
def make_cost(v,tau,prior=None,lam=0.0,use_lens=True):
    im,dt,blobs=frame(v); h,w=dt.shape
    def c(p):
        uv,Xc,R=project(C[:,:3],p); vis=visible(C[:,3:6],Xc,R)
        m=vis&(uv[:,0]>=0)&(uv[:,0]<w-1)&(uv[:,1]>=0)&(uv[:,1]<h-1)
        if m.sum()<20: return 1e3
        d=np.minimum(dt[uv[m,1].astype(int),uv[m,0].astype(int)],tau)
        val=float((WT[m]*d**2).sum()/WT[m].sum())
        val+=0.5*max(0,40-(C[m,6]==1).sum())/40*tau**2
        if use_lens and blobs:
            lc=project(LENS3,p)[0].mean(0); dd=min(np.linalg.norm(lc-b) for b in blobs); val+=0.3*min(dd,tau*2)**2/4
        if prior is not None: val+=lam*float((((p-prior)/[0.02,0.02,0.02,0.004,0.004,0.02])**2).sum())
        return val
    return c
def fit(v,p0,prior=None,lam=0.0,taus=(8,5,3)):
    p=np.array(p0,float)
    for tau in taus:
        p=minimize(make_cost(v,tau,prior,lam),p,method='Powell',options={'xtol':1e-5,'ftol':1e-7,'maxfev':3000,'direc':np.diag([0.015,0.015,0.015,0.004,0.004,0.02])}).x
    return p,float(make_cost(v,3,use_lens=False)(p))
def quality(v,p):
    im,dt,blobs=frame(v); h,w=dt.shape
    uv,Xc,R=project(C[:,:3],p); vis=visible(C[:,3:6],Xc,R)
    m=vis&(uv[:,0]>=0)&(uv[:,0]<w-1)&(uv[:,1]>=0)&(uv[:,1]<h-1)
    d=dt[uv[m,1].astype(int),uv[m,0].astype(int)]; eye=C[m,6]==1
    return dict(n=int(m.sum()),neye=int(eye.sum()),near=float((d<2).mean()) if m.any() else 0.0,near_eye=float((d[eye]<2).mean()) if eye.any() else 0.0)
