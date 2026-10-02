import numpy as np,sys
from gl import load; from rast import *; from skel import *
def eye_tex():
    T=np.full((64,64,3),245.,np.float32); yy,xx=np.mgrid[0:64,0:64]
    r=np.hypot(xx-34,yy-31); T[r<17]=(25,45,150); T[r<8]=(10,10,20); return T
def add_sim(pr,tx,dz=-0.008):
    tx.append(eye_tex()); ti=len(tx)-1
    for s in (1,-1):
        H=pr[14]['P']; m=(s*H[:,0]>0.05)&(s*H[:,0]<0.15)&(H[:,1]>2.42)&(H[:,1]<2.56)&(H[:,2]>0.22)
        A=np.c_[H[m][:,0],H[m][:,1],np.ones(m.sum())]; co=np.linalg.lstsq(A,H[m][:,2],rcond=None)[0]
        xs=np.linspace(s*0.058,s*0.165,9); ys=np.linspace(2.418,2.548,9); X,Y=np.meshgrid(xs,ys)
        Z=co[0]*X+co[1]*Y+co[2]+dz
        P=np.c_[X.ravel(),Y.ravel(),Z.ravel()]; UV=np.c_[(X.ravel()-xs.min())/(xs.max()-xs.min()) if s>0 else (xs.max()-X.ravel())/(xs.max()-xs.min()),(Y.max()-Y.ravel())/(ys.max()-ys.min())]
        F=[]
        for i in range(8):
            for j in range(8):
                a=i*9+j; F+=[[a,a+1,a+10],[a,a+10,a+9]]
        pr.append(dict(P=P,Q=P,UV=UV,I=np.array(F),mat=ti,J=np.zeros((81,4)),W=np.c_[np.ones(81),np.zeros((81,3))]))
if __name__=='__main__':
    ims=[]
    for f in sys.argv[2:]:
        g,pr,_=load(f); tx=textures(g); add_sim(pr,tx)
        ims.append(render(pr,tx,'front',(-0.22,2.28),(0.22,2.66),480)[0])
    S=Image.new('RGB',(sum(i.width for i in ims),ims[0].height)); x=0
    for i in ims: S.paste(i,(x,0)); x+=i.width
    S.save(sys.argv[1])
