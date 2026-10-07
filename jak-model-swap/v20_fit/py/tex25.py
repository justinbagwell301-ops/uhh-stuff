import numpy as np, cv2, sys
sys.path.insert(0,'/home/user/work/py')
import atlas, facehd, animeyes25
from scipy.spatial import cKDTree
def mouth_paint(S, split, col, inside_rgb=(38,16,12), line_k=0.62, line_w=0.0011):
    """dark mouth interior (as in the Jak 2/3 launcher renders when the mouth opens), a clean lip line
    (Jak 1 video: thin dark brown line), and no painted philtrum line"""
    sys.path.insert(0,'/home/user/work/fit26'); import mouthfix
    from scipy.spatial import cKDTree
    sp_=np.load(split); Vh,Fh=sp_['Vh'],sp_['Fh']; nh=len(Fh)
    inner,fz=mouthfix.classify(Vh,Fh); bag=mouthfix.mouth_bag(Vh,Fh,inner,fz)
    tb=bag[Fh].sum(1)>=2
    t=S['t']; X=S['X']; head=t<nh; tt=np.where(head,t,0)
    inside=head&tb[tt]
    # the inner faces of the lips (inside the fold, just behind the visible lip surface) are seen when the mouth opens
    reg=mouthfix.region(X)&head; _,fzt=mouthfix.classify(Vh,Fh,X[reg],margin=0.0)
    xs0,ys0,xc0=mouthfix.seam(Vh,Fh,bag)
    fold=np.zeros(len(X),bool); ri=np.where(reg)[0]
    fold[ri]=(np.nan_to_num(X[ri,2]-fzt,nan=0)<-0.0025)&(np.abs(X[ri,1]-np.interp(X[ri,0],xs0,ys0))<0.014)&(np.abs(X[ri,0])<xc0+0.006)
    inside|=fold
    col=col.copy(); col[inside]=np.array(inside_rgb[::-1],np.float32)
    # lip line on the front surface along the bag rim
    import scipy.sparse as sps
    n=len(Vh); E=np.r_[Fh[:,[0,1]],Fh[:,[1,2]],Fh[:,[2,0]]]
    rim=np.zeros(n,bool); m=bag[E[:,0]]!=bag[E[:,1]]; rim[E[m].ravel()]=True; rim&=bag
    rimv=Vh[rim]; rimv=rimv[rimv[:,2]>np.nanmax(Vh[bag,2])-0.02]
    kd=cKDTree(rimv); d,_=kd.query(X)
    xs,ys,xc=mouthfix.seam(Vh,Fh,bag)
    # smooth lip line along the seam curve (not the irregular rim of the mesh)
    ysx=np.interp(X[:,0],xs,ys); dy=X[:,1]-ysx
    fade=1-np.clip((np.abs(X[:,0])-(xc-0.012))/0.016,0,1)
    ln=head&~inside&(np.abs(dy)<0.004)&(np.abs(X[:,0])<xc+0.004)&(X[:,2]>0.25)
    k=1-(1-line_k)*np.exp(-(dy[ln]/line_w)**2)*fade[ln]
    col[ln]*=k[:,None]
    # philtrum: replace the painted vertical line with the colour beside it
    ph=head&~inside&(np.abs(X[:,0])<0.012)&(X[:,1]>xs.mean()*0+np.interp(0,xs,ys)+0.004)&(X[:,1]<2.392)&(X[:,2]>0.3)
    side=head&~inside&(np.abs(X[:,0])>0.014)&(np.abs(X[:,0])<0.026)&(X[:,2]>0.29)
    for y0 in np.arange(2.32,2.395,0.004):
        a=ph&(np.abs(X[:,1]-y0)<0.002); b=side&(np.abs(X[:,1]-y0)<0.003)
        if a.any() and b.sum()>5: col[a]=np.median(col[b],0)
    print('mouth paint: inside texels',int(inside.sum()),'lip line',int(ln.sum()),'philtrum',int(ph.sum()))
    return col
LID_LO=(50,42,32)   # video: warm dark brown shadow under the upper lid (was bluish)
def make(model, split, uvfile, shade, N=2048, sat=1.12, band=0.03, lid_rgb=(26,21,16), shift=0.012, out=None, open_cx=None):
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
        fr=np.clip((rho-ri)/np.maximum(rf-ri,1e-4),0,1)[:,None]        # 0 at the opening edge, 1 at the lid line
        lidc=np.array(LID_LO,np.float32)[::-1]*(1-fr)+lid*fr
        k=np.where(m)[0]; col[k]=col[k]*(1-t[:,None])+lidc*t[:,None]
    col=mouth_paint(S,split,col)
    img,_=facehd.compose(N,S['ys'],S['xs'],col,np.full(len(col),10.0),col,corr=False)
    if out: cv2.imwrite(out,img)
    return img
if __name__=='__main__':
    make(sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],int(sys.argv[5]),out=sys.argv[6])
