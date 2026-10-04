"""apply the mouth weights (computed on the welded v26base head) to any build (head prim = FaceHD or Material__79)"""
import numpy as np, sys
sys.path.insert(0,'/home/user/work/py'); sys.path.insert(0,'/home/user/work/fit26')
import glb, glbfull, mouthfix
from headmesh import Head
from scipy.spatial import cKDTree
def run(src,dst,base='/home/user/work/v26base.glb',wfile='/home/user/work/fit26/out/mouthw.npy'):
    J,B,P=glb.prims(base); h=Head(P); V=h.V; w=np.load(wfile)
    kd=cKDTree(V)
    M=glbfull.load(src); n=0
    for p in M['prims']:
        if p['mat'] not in ('FaceHD','Material__79'): continue
        X=p['attrs']['POSITION'].astype(float); d,i=kd.query(X)
        ok=d<1e-5; wm=np.where(ok,w[i],np.nan)
        jt=p['attrs']['JOINTS_0']; wt=p['attrs']['WEIGHTS_0']
        cur=(wt*(jt==mouthfix.MOUTH)).sum(1)
        wm=np.where(ok,wm,cur)
        jt2,wt2=mouthfix.apply_to_prim(jt,wt,wm); p['attrs']['JOINTS_0']=jt2.astype(np.uint8); p['attrs']['WEIGHTS_0']=wt2
        n+=int((np.abs(wm-cur)>0.02).sum())
    glbfull.save(M,dst,generator=M['asset'].get('generator'))
    print(src,'->',dst,'mouth weights changed on',n,'verts')
if __name__=='__main__':
    run(sys.argv[1],sys.argv[2])
