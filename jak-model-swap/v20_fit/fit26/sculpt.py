"""v26 lower-head sculpt from the video measurements (corrected poses):
A. chin recedes to the video profile, B. under-jaw + neck rebuilt by meridian remapping onto
   (jaw underside -> neck cylinder), C. smoothing of the new jaw edge / throat corner."""
import numpy as np, sys, json
sys.path.insert(0,'/home/user/work/py')
import glb
from headmesh import Head
from scipy.sparse.csgraph import connected_components
import scipy.sparse as sp
def ss(x,a,b):
    t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
PRM=dict(rx_b=0.078, rzf_b=0.085, rzb_b=0.088, zc_b=0.045, taper=0.0, round_up=0.03, zc=0.06, rzf=0.125, rzb=0.105, rx=0.085, ychin=2.255, zchin=0.265, slope=0.26, xcurv=0.3, ybot=2.0, chin_dz=0.028)
def Yj(x,z,p=PRM): return p['ychin']+p['slope']*np.maximum(0,p['zchin']-z)+p['xcurv']*x*x
def ellipse_pt(th,p=PRM,bottom=False):
    # point on the neck ellipse at angle th (th=0 front, +x positive); bottom=True: the base ring inside the collar
    c,s=np.cos(th),np.sin(th)
    rx,rzf,rzb,zc=(p['rx_b'],p['rzf_b'],p['rzb_b'],p['zc_b']) if bottom else (p['rx'],p['rzf'],p['rzb'],p['zc'])
    rz=np.where(c>0,rzf,rzb); r=1/np.sqrt((s/rx)**2+(c/rz)**2)
    # radius measured from the top axis (0,p['zc']) so both rings share the meridian angle
    X=s*r; Z=zc+c*r; return X,Z,np.hypot(X,Z-p['zc'])
def chin_recede(V,hv,p=PRM):
    x,y,z=V[:,0],V[:,1],V[:,2]; ax=np.abs(x)
    # profile correction: 0 at the lower lip (y>=2.31), growing to chin_dz at y=2.255, front only
    a=(1-ss(y,2.285,2.315))*ss(y,2.20,2.235)
    lat=1-ss(ax,0.05,0.12); fr=ss(z,0.18,0.26)
    V=V.copy(); V[:,2]-=p['chin_dz']*a*lat*fr*hv; return V
def remap(V,hv,p=PRM,face_tree=None):
    x,y,z=V[:,0],V[:,1],V[:,2]
    th=np.arctan2(x,z-p['zc'])
    yj=Yj(x,z,p)
    zone=hv&(y<yj+0.002)&(y>p['ybot']-1e-6)
    # jaw edge per theta: outermost current surface point near height Yj in that direction
    nb=180; bins=np.linspace(-np.pi,np.pi,nb+1); bc=(bins[:-1]+bins[1:])/2
    band=hv&(np.abs(y-yj)<0.006)
    rad=np.hypot(x,z-p['zc'])
    RJ=np.full(nb,np.nan); YJ=np.full(nb,np.nan)
    bi=np.clip(np.digitize(th,bins)-1,0,nb-1)
    for b in range(nb):
        m=band&(bi==b)
        if m.any(): k=np.argmax(np.where(m,rad,-1)); RJ[b]=rad[k]; YJ[b]=yj[k]
    ok=~np.isnan(RJ); RJ=np.interp(bc,bc[ok],RJ[ok],period=2*np.pi); YJ=np.interp(bc,bc[ok],YJ[ok],period=2*np.pi)
    RJ=np.convolve(np.r_[RJ[-4:],RJ,RJ[:4]],np.ones(9)/9,'valid'); YJ=np.convolve(np.r_[YJ[-4:],YJ,YJ[:4]],np.ones(9)/9,'valid')
    out=V.copy(); i=np.where(zone)[0]
    t=th[i]; rj=np.interp(t,bc,RJ,period=2*np.pi); yjt=np.interp(t,bc,YJ,period=2*np.pi)
    ex,ez,er=ellipse_pt(t,p); rj=np.maximum(rj,er+0.002)
    # current meridian parameter (0 at the jaw edge, 1 at the bottom), by height
    s=np.clip((yjt-y[i])/(yjt-p['ybot']),0,1)
    # target path: jaw edge -> throat (under-jaw, gently rising inward) -> neck bottom
    ythroat=yjt-0.012
    bx,bz,br=ellipse_pt(t,p,bottom=True)
    L1=np.hypot(rj-er,yjt-ythroat); L2=np.hypot(ythroat-p['ybot'],er-br); Lt=L1+L2; d=s*Lt
    u=np.clip(d/np.maximum(L1,1e-6),0,1); v=np.clip((d-L1)/np.maximum(L2,1e-6),0,1)
    # neck: straight from the throat ring down to the base ring (smoothstep in height so it is vertical under the jaw)
    vv=v*v*(3-2*v)*0+v
    r_neck=er+(br-er)*ss(vv,0.15,1.0); y_neck=ythroat+(p['ybot']-ythroat)*vv
    r_new=np.where(d<L1,rj+(er-rj)*u,r_neck); y_new=np.where(d<L1,yjt+(ythroat-yjt)*u,y_neck)
    out[i,0]=np.sin(t)*r_new; out[i,2]=p['zc']+np.cos(t)*r_new; out[i,1]=y_new
    return out,zone
def smooth(V,h,wt,iters=20,lam=0.5):
    """weighted Laplacian smoothing; wt in [0,1] per vertex"""
    A=h.A; deg=np.asarray(A.sum(1)).ravel(); V=V.copy(); m=wt>0; w=(lam*wt)[m][:,None]
    for _ in range(iters):
        avg=(A@V)/np.maximum(deg,1)[:,None]; V[m]+=w*(avg[m]-V[m])
    return V
def taper(V,hv,p):
    """lower cheeks / jaw sides narrow toward the chin (U-shaped jaw seen from the front)"""
    x,y,z=V[:,0],V[:,1],V[:,2]; ax=np.abs(x)
    k=p.get('taper',0.0)
    a=(1-ss(y,2.27,2.37))*ss(y,2.22,2.25)*ss(ax,0.06,0.12)*ss(z,-0.02,0.06)
    V=V.copy(); V[:,0]-=np.sign(x)*k*a*hv
    # cheek fullness: lower cheeks outward (front-view outline is ~1 cm wider per side at mouth height)
    c=p.get('cheek',0.0)
    b=ss(y,2.26,2.32)*(1-ss(y,2.36,2.43))*ss(ax,0.07,0.12)*ss(z,-0.03,0.04)*(1-ss(z,0.24,0.30))
    V[:,0]+=np.sign(x)*c*b*hv
    return V
def build(src='/home/user/work/v23.glb',p=PRM,smooth_iters=25):
    J,B,P=glb.prims(src); h=Head(P)
    nc,lab=connected_components(h.A,directed=False); big=np.argmax(np.bincount(lab)); hv=lab==big
    V0=h.V.copy()
    V1=taper(chin_recede(V0,hv,p),hv,p)
    V2,zone=remap(V1,hv,p)
    # smoothing band: zone + 1.5 cm above the jaw edge, not the lips
    x,y,z=V2[:,0],V2[:,1],V2[:,2]
    yj=Yj(V1[:,0],V1[:,2],p)
    dy=V1[:,1]-yj
    wt=hv*(1-ss(dy,p.get('round_up',0.03),p.get('round_up',0.03)+0.015))*ss(V1[:,1],p['ybot']+0.02,p['ybot']+0.06)
    lips=(1-ss(np.abs(V1[:,0]),0.06,0.085))*ss(V1[:,1],2.285,2.30)*ss(V1[:,2],0.22,0.26)
    wt=wt*(1-lips)
    V3=smooth(V2,h,wt,smooth_iters)
    band=wt>0
    return h,V0,V3,zone,band
if __name__=='__main__':
    h,V0,V,zone,band=build()
    print('zone verts',zone.sum(),'band',band.sum(),'max move',np.abs(V-V0).max().round(3))
    np.save('/home/user/work/fit26/out/V_sculpt.npy',V)
