import numpy as np, cv2, sys
sys.path.insert(0,'/home/user/work/py')
import atlas, facehd, animeyes25
from scipy.spatial import cKDTree
def make(model, split, uvfile, shade, N=2048, sat=1.12, band=0.03, lid_rgb=(22,18,26), shift=0.012, out=None, open_cx=None):
    animeyes25.OPEN_CX=open_cx
    import bake
    S=bake.setup(model,split,uvfile,N)
    sp=np.load(split); V=np.r_[sp['Vh'],sp['Ve']]; rel=np.load(shade)
    Bc=np.clip(S['B'],0,None); Bc/=Bc.sum(1,keepdims=True)
    r=(rel[S['F'][S['t']]]*Bc).sum(1)
    base=S['fallback'].astype(np.float32)   # BGR
    # remove small dark painted details (old nostril dots, creases) on the face: compare with a 1 cm 3D neighbourhood mean
    X=S['X']; face=(~S['is_eye'])&(X[:,2]>0.2)&(np.abs(X[:,0])<0.22)&(X[:,1]>2.28)&(X[:,1]<2.62)
    fi=np.where(face)[0]; kd=cKDTree(X[fi]); sub=fi[::7]
    nb=kd.query_ball_point(X[sub],0.008)
    mloc=np.array([np.median(base[fi[n]],0) if len(n) else base[s] for n,s in zip(nb,sub)])
    kd2=cKDTree(X[sub]); _,j=kd2.query(X[fi],k=1); loc=mloc[j]
    Lb=base[fi].mean(1); Ll=loc.mean(1); dark=np.clip((Ll*0.85-Lb)/(Ll*0.15),0,1)
    base[fi]=base[fi]*(1-dark[:,None])+loc*dark[:,None]
    # nostrils: the video shows no nostril holes -> paint the cavities in the nose's skin tone
    ax=np.abs(X[:,0]); nose=(~S['is_eye'])&(ax<0.05)&(X[:,1]>2.37)&(X[:,1]<2.43)&(X[:,2]>0.29)
    ref=np.median(base[nose&(X[:,1]>2.405)],0)
    nos=nose&(ax>0.004)&(X[:,1]<2.418)&(base.mean(1)<ref.mean()*0.9)
    base[nos]=ref
    hsv=cv2.cvtColor(base.reshape(-1,1,3).astype(np.uint8),cv2.COLOR_BGR2HSV).reshape(-1,3).astype(np.float32)
    hsv[:,1]=np.clip(hsv[:,1]*sat,0,255)
    base=cv2.cvtColor(hsv.reshape(-1,1,3).astype(np.uint8),cv2.COLOR_HSV2BGR).reshape(-1,3).astype(np.float32)
    col=base*r[:,None]
    # dark upper-lid band on the eyelid plates (the shadowed top of the eye in the video)
    X=S['X']; th=np.linspace(-np.pi,np.pi,256,endpoint=False)
    lid=np.array(lid_rgb[::-1],np.float32)
    for s in (1,-1):
        c=np.array([s*(0.108+shift*0.8),2.48])
        r_in=animeyes25.ps3_opening(c,s,th,band=band); r_full=animeyes25.ps3_opening(c,s,th,band=0)
        m=(np.sign(X[:,0])==s)&(S['is_eye']|(X[:,2]>0.2))
        d=X[m,:2]-c; a=np.arctan2(d[:,1],d[:,0]); rho=np.hypot(*d.T)
        ri=np.interp(a,th,r_in,period=2*np.pi); rf=np.interp(a,th,r_full,period=2*np.pi)
        top=np.clip(np.sin(a),0,1)
        edge=rf+0.0015*top                      # a little past the PS3 outline
        t=np.clip((edge-rho)/0.002,0,1)*(rho>=ri-0.003)*(top>0.05)   # 1 inside the band, soft 2 mm outer edge
        k=np.where(m)[0]; col[k]=col[k]*(1-t[:,None])+lid*t[:,None]
    img,_=facehd.compose(N,S['ys'],S['xs'],col,np.full(len(col),10.0),col,corr=False)
    if out: cv2.imwrite(out,img)
    return img
if __name__=='__main__':
    make(sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],int(sys.argv[5]),out=sys.argv[6])
