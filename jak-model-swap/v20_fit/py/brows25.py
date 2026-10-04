import numpy as np, sys
sys.path.insert(0,'/home/user/work/py')
import glbfull
from scipy.interpolate import griddata
def tweak(path, out, thick=1.3, droop=0.004, skinmat='FaceHD'):
    M=glbfull.load(path)
    head=[p for p in M['prims'] if p['mat']==skinmat][0]['attrs']['POSITION'].astype(float)
    F=head[(head[:,1]>2.40)&(head[:,1]<2.70)&(np.abs(head[:,0])<0.26)&(head[:,2]>0.15)]
    key=np.round(F[:,:2]/0.004).astype(int); order=np.lexsort((-F[:,2],key[:,1],key[:,0]))
    Fs=F[order]; ks=key[order]; first=np.ones(len(ks),bool); first[1:]=np.any(ks[1:]!=ks[:-1],axis=1); F=Fs[first]
    zskin=lambda x,y: griddata(F[:,:2],F[:,2],np.stack([x,y],1),method='linear')
    p=[q for q in M['prims'] if q['mat']=='Material__76'][0]
    X=p['attrs']['POSITION'].astype(float); Y=X.copy(); m=X[:,1]>2.45
    off=X[m,2]-zskin(X[m,0],X[m,1])
    for s in (1,-1):
        ms=m&(np.sign(X[:,0])==s); ax=np.abs(X[ms,0])
        c=np.polyfit(ax,X[ms,1],2); yc=np.polyval(c,ax)
        t=(ax-ax.min())/(ax.max()-ax.min())
        Y[ms,1]=yc+(X[ms,1]-yc)*thick - droop*(1-t)**2
    zs=zskin(Y[m,0],Y[m,1]); ok=np.isfinite(zs)&np.isfinite(off)
    Ym=Y[m]; Ym[ok,2]=zs[ok]+off[ok]; Y[m]=Ym
    p['attrs']['POSITION']=Y.astype(np.float32)
    glbfull.save(M,out)
if __name__=='__main__':
    tweak(sys.argv[1],sys.argv[2])
