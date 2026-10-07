"""Which head triangles are seen inside the mouth opening when the jaw is open (rendered from several views),
and which are seen at rest; returns per-triangle visibility counts for the split head mesh."""
import numpy as np, sys, json
sys.path.insert(0,'/home/user/work/py'); sys.path.insert(0,'/home/user/work/fit26'); sys.path.insert(0,'/home/user/uhh-stuff/jak-model-swap/tools')
import skel, mouthfix
def raster_ids(V,F,cam,W,H,sel):
    """z-buffered triangle id image (triangles in sel only)"""
    R=np.array(cam['R']); t=np.array(cam['t']); f=cam['f']
    Xc=V@R.T+t; u=f*Xc[:,0]/Xc[:,2]+W/2; v=f*Xc[:,1]/Xc[:,2]+H/2; z=Xc[:,2]
    ids=np.full((H,W),-1,np.int64); zb=np.full((H,W),np.inf)
    for k in np.where(sel)[0]:
        a,b,c=F[k]; xs=np.array([u[a],u[b],u[c]]); ys=np.array([v[a],v[b],v[c]])
        x0=max(int(np.floor(xs.min())),0); x1=min(int(np.ceil(xs.max())),W-1); y0=max(int(np.floor(ys.min())),0); y1=min(int(np.ceil(ys.max())),H-1)
        if x1<x0 or y1<y0: continue
        gx,gy=np.meshgrid(np.arange(x0,x1+1)+0.5,np.arange(y0,y1+1)+0.5)
        d=(ys[1]-ys[2])*(xs[0]-xs[2])+(xs[2]-xs[1])*(ys[0]-ys[2])
        if abs(d)<1e-12: continue
        l1=((ys[1]-ys[2])*(gx-xs[2])+(xs[2]-xs[1])*(gy-ys[2]))/d; l2=((ys[2]-ys[0])*(gx-xs[2])+(xs[0]-xs[2])*(gy-ys[2]))/d; l3=1-l1-l2
        m=(l1>=-1e-4)&(l2>=-1e-4)&(l3>=-1e-4)
        if not m.any(): continue
        zz=l1*z[a]+l2*z[b]+l3*z[c]
        sub=zb[y0:y1+1,x0:x1+1]; si=ids[y0:y1+1,x0:x1+1]; upd=m&(zz<sub)
        sub[upd]=zz[upd]; si[upd]=k
    return ids
def look(C,T,f,W,H):
    C=np.array(C,float);T=np.array(T,float); z=T-C; z/=np.linalg.norm(z)
    up=np.array([0,1.,0]); x=np.cross(z,up); x/=np.linalg.norm(x); y=np.cross(z,x)
    R=np.array([x,y,z]); return {'R':R.tolist(),'t':(-R@C).tolist(),'f':f}
def views():
    T=[0,2.32,0.3]; out=[]
    for yaw in (-40,-20,0,20,40):
        for pit in (-15,0,15):
            r=np.radians(yaw); p=np.radians(pit); D=3.0
            out.append(look([D*np.sin(r)*np.cos(p),T[1]+D*np.sin(p),T[2]+D*np.cos(r)*np.cos(p)],T,9000,400,400))
    return out
def run(Vh,Fh,wv,angs=(8,15,22)):
    c=Vh[Fh].mean(1); sel=(np.abs(c[:,0])<0.12)&(c[:,1]>2.22)&(c[:,1]<2.42)&(c[:,2]>0.1)
    jt=np.zeros((len(Vh),4),np.uint8); wt=np.zeros((len(Vh),4),np.float32); jt[:,0]=mouthfix.MOUTH; jt[:,1]=mouthfix.NECKB; wt[:,0]=wv; wt[:,1]=1-wv
    rest=np.zeros(len(Fh)); opened=np.zeros(len(Fh))
    for cam in views():
        ids=raster_ids(Vh,Fh,cam,400,400,sel); k=ids[ids>=0]; rest+=np.bincount(k,minlength=len(Fh))
        for a in angs:
            Vo=skel.apply(Vh.astype(float),jt,wt,skel.globals_({'mouth':skel.R((1,0,0),a)}))
            ids=raster_ids(Vo,Fh,cam,400,400,sel); k=ids[ids>=0]; opened+=np.bincount(k,minlength=len(Fh))/len(angs)
    return rest,opened
