# Trace PS3 eye openings (non-skin region around the iris) and back-project them onto the game eyeball mesh.
import cv2, numpy as np, json, sys
sys.path.insert(0,'/home/user/work/py'); import bake
from scipy import ndimage
RIP=json.load(open('/home/user/uhh-stuff/jak-model-swap/tools/rip_eyes.json'))
def eyemesh(side):
    k='rip_jak.glb:programmer_eye_left' if side>0 else 'rip_jak.glb:programmer_eye_right'
    return np.array(RIP[k]['P'],float), np.array(RIP[k]['I'],int).reshape(-1,3)
def ray_tri(O, D, T):
    """O (3,), D (n,3), T (m,3,3) -> nearest t per ray (nan if none)"""
    e1=T[:,1]-T[:,0]; e2=T[:,2]-T[:,0]
    out=np.full(len(D),np.nan)
    for i,d in enumerate(D):
        p=np.cross(d,e2); det=(e1*p).sum(1); ok=np.abs(det)>1e-12; inv=1/np.where(ok,det,1)
        s=O-T[:,0]; u=(s*p).sum(1)*inv; q=np.cross(s,e1); v=(q*d).sum(1)*inv; t=(e2*q).sum(1)*inv
        m=ok&(u>=0)&(v>=0)&(u+v<=1)&(t>0)
        if m.any(): out[i]=t[m].min()
    return out
def ray_plane(O,D,p0,n):
    return ((p0-O)@n)/(D@n)
def segment(img, cam, side):
    u,v,z=bake.project(cam,np.array([[0.11*side,2.49,0.29]])); hp=cam['f']*0.085/z[0]
    x0,y0,x1,y1=int(u[0]-hp),int(v[0]-hp),int(u[0]+hp),int(v[0]+hp)
    crop=img[y0:y1,x0:x1]; h=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV).astype(int); H,S,V=h[...,0],h[...,1],h[...,2]
    skin=(H>=3)&(H<=26)&(S>40)&(V>28)
    brow=(H>=30)&(H<=95)&(S>35)&(V>=27)
    m=ndimage.binary_opening(~skin&~brow,iterations=1)
    lab,n=ndimage.label(m)
    if n==0: return None
    cy,cx=(y1-y0)//2,(x1-x0)//2; r=int(hp*0.55)
    white=(S<75)&(V>105)
    # component holding most white pixels near the centre
    best=0;L=0
    for i in range(1,n+1):
        mm=lab==i; cnt=(mm&white).sum()
        yy,xx=np.nonzero(mm)
        if cnt>best and abs(yy.mean()-cy)<r and abs(xx.mean()-cx)<r: best=cnt;L=i
    if L==0: return None
    reg=ndimage.binary_fill_holes(lab==L)
    reg=ndimage.binary_opening(reg,iterations=2)
    cs,_=cv2.findContours(reg.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    c=max(cs,key=cv2.contourArea).reshape(-1,2).astype(float)+[x0,y0]
    return c, reg, (x0,y0,x1,y1)
def backproject(cam, pts, side):
    R=np.array(cam['R']); t=np.array(cam['t']); O=-R.T@t
    cx=cam.get('cx',cam['W']/2); cy=cam.get('cy',cam['H']/2)
    dc=np.c_[(pts[:,0]-cx)/cam['f'],(pts[:,1]-cy)/cam['f'],np.ones(len(pts))]; D=dc@R; D/=np.linalg.norm(D,axis=1,keepdims=True)
    P,I=eyemesh(side); tt=ray_tri(O,D,P[I])
    X=O+D*tt[:,None]
    # fallback: plane through eye mesh front for misses
    miss=np.isnan(tt)
    if miss.any():
        p0=P.mean(0); n=np.array([0.25*side,0,1.0]); n/=np.linalg.norm(n)
        tp=ray_plane(O,D[miss],p0,n); X[miss]=O+D[miss]*tp[:,None]
    return X, miss
