"""Cut the lips apart: remove the thin fold triangles at the lip line that would stretch across the opening,
so an open mouth shows the dark inside (as in the Jak 2/3 launcher renders)."""
import numpy as np, sys
sys.path.insert(0,'/home/user/work/py'); sys.path.insert(0,'/home/user/work/fit26'); sys.path.insert(0,'/home/user/uhh-stuff/jak-model-swap/tools')
import glbfull, skel, mouthfix
def run(src,dst,ang=20,ratio_min=2.5,depth=0.015):
    M=glbfull.load(src); p=[q for q in M['prims'] if q['mat']=='FaceHD'][0]
    X=p['attrs']['POSITION'].astype(float); I=p['I'].reshape(-1,3).astype(np.int64)
    G0=skel.globals_({}); G=skel.globals_({'mouth':skel.R((1,0,0),ang)})
    Xo=skel.apply(X,p['attrs']['JOINTS_0'],p['attrs']['WEIGHTS_0'],G)
    def area(V): T=V[I]; return np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1)/2
    a0=area(X); r=area(Xo)/np.maximum(a0,1e-12)
    # welded copy for the front surface / seam
    key=np.round(X/1e-5).astype(np.int64); _,first,inv=np.unique(key,axis=0,return_index=True,return_inverse=True); inv=inv.ravel()
    Vw=X[first]; Fw=inv[I]
    c=X[I].mean(1)
    _,fz=mouthfix.classify(Vw,Fw,c,margin=0.0)
    inner,fzv=mouthfix.classify(Vw,Fw); bag=mouthfix.mouth_bag(Vw,Fw,inner,fzv); xs,ys,xc=mouthfix.seam(Vw,Fw,bag)
    ysx=np.interp(c[:,0],xs,ys); dz=np.nan_to_num(c[:,2]-fz,nan=-1)
    cut=(r>ratio_min)&(dz>-depth)&(np.abs(c[:,0])<xc+0.006)&(np.abs(c[:,1]-ysx)<0.015)&(c[:,2]>0.2)
    p['I']=I[~cut].astype(np.uint32).ravel()
    glbfull.save(M,dst,generator=M['asset'].get('generator'))
    print(src,'->',dst,'cut',int(cut.sum()),'triangles at the lip line; seam y',round(float(np.interp(0,xs,ys)),4),'corner x',round(xc,3))
if __name__=='__main__':
    run(sys.argv[1],sys.argv[2])
