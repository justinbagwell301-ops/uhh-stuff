# Split the head component (head+neck+ears) of Material__79 and EyeMask out for a new UV atlas.
import numpy as np, sys, json
sys.path.insert(0,'/home/user/work/py')
import glb
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
def head_tris(p):
    X=p['POSITION'].astype(float); I=p['I']
    key=np.round(X/1e-5).astype(np.int64); _,wid,inv=np.unique(key,axis=0,return_index=True,return_inverse=True); inv=inv.ravel()
    F=inv[I]; n=len(wid)
    A=coo_matrix((np.ones(F.size),(F.ravel(),np.roll(F,1,axis=1).ravel())),shape=(n,n))
    nc,lab=connected_components(A,directed=False)
    big=np.argmax(np.bincount(lab))
    return lab[F[:,0]]==big, inv, wid
if __name__=='__main__':
    src,out=sys.argv[1:3]
    J,BIN,P=glb.prims(src)
    p=[q for q in P if q['mat']=='Material__79'][0]; e=[q for q in P if q['mat']=='EyeMask'][0]
    ht,inv,wid=head_tris(p)
    # welded head mesh
    Fh=inv[p['I'][ht]]; used=np.unique(Fh); remap=-np.ones(len(wid),int); remap[used]=np.arange(len(used))
    Vh=p['POSITION'][wid[used]].astype(float); Fh=remap[Fh]
    # eyemask welded
    Xe=e['POSITION'].astype(float); ke=np.round(Xe/1e-5).astype(np.int64); _,we,ie=np.unique(ke,axis=0,return_index=True,return_inverse=True); ie=ie.ravel()
    Ve=Xe[we]; Fe=ie[e['I']]
    np.savez(out,Vh=Vh,Fh=Fh,Ve=Ve,Fe=Fe,head_tri_mask=ht,head_corner_orig=p['I'][ht],eye_corner_orig=e['I'])
    print('head',len(Vh),len(Fh),'eye',len(Ve),len(Fe))
