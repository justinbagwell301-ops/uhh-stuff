# Build a glb whose head skin + eyelid plates use a new UV atlas and a new baked texture.
import numpy as np, cv2, sys, json
sys.path.insert(0,'/home/user/work/py')
import glbfull
from scipy.ndimage import distance_transform_edt

def dilate_fill(img, mask, iters=None):
    """fill pixels outside mask with nearest inside colour"""
    d,ind=distance_transform_edt(~mask, return_indices=True)
    return img[ind[0],ind[1]]

def compose(N, ys, xs, m, sw, fallback, lo=0.15, hi=0.8, corr=True):
    fb=fallback.astype(np.float32)
    if corr:
        sel=sw>1.0
        A=np.c_[fb[sel],np.ones(sel.sum())]
        coef,*_=np.linalg.lstsq(A,m[sel],rcond=None)
        fbc=np.c_[fb,np.ones(len(fb))]@coef
    else: fbc=fb
    a=np.clip((sw-lo)/(hi-lo),0,1); a=a*a*(3-2*a)
    col=a[:,None]*m+(1-a[:,None])*fbc
    img=np.zeros((N,N,3),np.float32); mask=np.zeros((N,N),bool)
    img[ys,xs]=col; mask[ys,xs]=True
    img=dilate_fill(img,mask)
    return np.clip(img,0,255).astype(np.uint8), a

def build(src, dst, split, uvfile, tex_bgr, matname='FaceHD'):
    M=glbfull.load(src); d=np.load(split); UV=np.load(uvfile)
    nh=len(d['Fh'])
    ok,png=cv2.imencode('.png',tex_bgr); png=png.tobytes()
    hp=[p for p in M['prims'] if p['mat']=='Material__79'][0]; ep=[p for p in M['prims'] if p['mat']=='EyeMask'][0]
    def newprim(p, corner_orig, uvc, mat):
        co=corner_orig.reshape(-1); uv=uvc.reshape(-1,2).astype(np.float64)
        key=np.c_[co, np.round(uv*1e6).astype(np.int64)]
        _,first,inv=np.unique(key,axis=0,return_index=True,return_inverse=True); inv=inv.ravel()
        at={k:np.asarray(v)[co[first]] for k,v in p['attrs'].items() if k!='TEXCOORD_0'}
        t=uv[first].copy(); t[:,1]=1-t[:,1]; at['TEXCOORD_0']=t.astype(np.float32)
        return {'attrs':at,'I':inv.reshape(-1,3).astype(np.uint32),'mat':mat}
    head=newprim(hp, d['head_corner_orig'], UV[:nh], matname)
    eye=newprim(ep, d['eye_corner_orig'], UV[nh:], 'EyeMask')
    # legs: remaining triangles of Material__79
    I=hp['I'].reshape(-1,3); legs_I=I[~d['head_tri_mask']]
    used=np.unique(legs_I); remap=-np.ones(len(hp['attrs']['POSITION']),np.int64); remap[used]=np.arange(len(used))
    hp['attrs']={k:np.asarray(v)[used] for k,v in hp['attrs'].items()}; hp['I']=remap[legs_I].astype(np.uint32)
    ix=lambda q:[i for i,x in enumerate(M['prims']) if x is q][0]
    M['prims'][ix(ep)]=eye
    M['prims'].insert(ix(hp)+1, head)
    mj=json.loads(json.dumps(M['mats']['Material__79']['json'])); 
    M['mats'][matname]={'json':mj,'image':png,'image_name':matname,'mime':'image/png','sampler':M['mats']['Material__79']['sampler']}
    M['mats']['EyeMask']['image']=png
    glbfull.save(M,dst)

if __name__=='__main__':
    src,dst,bakefile,N=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4])
    d=np.load(bakefile); m=np.load(bakefile.replace('.npz','')+'_m.npy') if False else None
