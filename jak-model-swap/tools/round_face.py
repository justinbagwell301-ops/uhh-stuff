"""Round Jak's face toward the launcher-video look: full smooth cheeks, a U-shaped jaw, a round chin and no cheekbone crest.

The cheek/jaw/chin zone is inflated along the surface normal while it is smoothed (like blowing up a balloon): flat planes and
the cheekbone/jaw-corner creases bulge into round forms, hollows fill in. The eye ring, neck cut, ears, brow line and (mostly) the lips
and nose tip are pinned or protected so the eyelids still fit.

    python3 round_face.py IN.glb OUT.glb [--puff 0.0004] [--iters 60] [--taper 1.6] [--tex-sigma 20] [--tex-amount 0.75] [--final 60]

Run on a Jak glb after make_hires.py (main and static-eyes). Head normals are recomputed at the end.
"""
import json,struct,sys,io,numpy as np
from PIL import Image,ImageDraw,ImageFilter
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
from gl import load
from writer import write
from subdiv import smooth_normals
from smooth_face import ss,EYE_C,EYE_R
def zone(Q,eye=True):
    """0..1 weight of the area that gets rounded: cheeks, jaw and chin, below the eye ring (eye=False: without the eye-ring pin)."""
    x,y,z=Q[:,0],Q[:,1],Q[:,2]; ax=np.abs(x)
    m=ss(0.0,0.10,z)*ss(2.15,2.24,y)*(1-ss(2.44,2.50,y))*(1-ss(0.19,0.27,ax))      # not out to the ears
    r=np.sqrt(((ax-EYE_C[0])/EYE_R[0])**2+((y-EYE_C[1])/EYE_R[1])**2)
    if eye: m*=ss(1.15,1.8,r)
    rl=np.sqrt((ax/0.085)**2+((y-2.322)/0.032)**2); m*=0.8+0.2*ss(0.9,1.5,rl)               # lips (barely protected: a hard step makes pouches)
    rn=np.sqrt((ax/0.05)**2+((y-2.385)/0.055)**2)*(z>0.30)+9*(z<=0.30); m*=0.5+0.5*ss(0.9,1.5,rn)   # nose tip
    return m
def build(P,I):
    key=np.round(P/1e-5).astype(np.int64); _,first,inv=np.unique(key,axis=0,return_index=True,return_inverse=True); inv=inv.ravel()
    Q=P[first].astype(float); n=len(Q); F=inv[I]
    E=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]); ek=E.min(1).astype(np.int64)*n+E.max(1); u,cnt=np.unique(ek,return_counts=True)
    ul,uh=u//n,u%n; fixed=np.zeros(n,bool); b=cnt!=2; fixed[ul[b]]=True; fixed[uh[b]]=True
    A=sp.coo_matrix((np.ones(len(u)),(ul,uh)),shape=(n,n)); A=(A+A.T).tocsr()
    return Q,F,A,fixed,inv
def vnormals(Q,F):
    fn=np.cross(Q[F[:,1]]-Q[F[:,0]],Q[F[:,2]]-Q[F[:,0]]); acc=np.zeros_like(Q)
    for c in range(3): np.add.at(acc,F[:,c],fn)
    return acc/(np.linalg.norm(acc,axis=1,keepdims=True)+1e-12)
def round_zone(Q,F,A,fixed,w,puff,iters,lam=0.5,mu=-0.53):
    deg=np.asarray(A.sum(1)).ravel(); free=(~fixed)&(deg>0); w=np.where(free,w,0.0); Q=Q.copy()
    for _ in range(iters):
        Q+=(puff*w)[:,None]*vnormals(Q,F)                                  # pressure
        for k in (lam,mu):                                                  # Taubin smoothing (weighted by the zone, so the border stays put)
            Q+=(k*w)[:,None]*((A@Q)/np.maximum(deg,1)[:,None]-Q)
    return Q
TAPER_Y=[2.16,2.20,2.24,2.28,2.32,2.36,2.40,2.44]
TAPER_S=[0.86,0.88,0.91,0.95,0.98,1.00,1.00,1.00]    # the reference jaw is a narrower U/egg: ease the width in below the cheeks
def taper_move(Q,k):
    x,y,z=Q[:,0],Q[:,1],Q[:,2]; ax=np.abs(x); sc=1+(np.interp(y,TAPER_Y,TAPER_S)-1)*k
    r=np.sqrt(((ax-EYE_C[0])/EYE_R[0])**2+((y-EYE_C[1])/EYE_R[1])**2)
    D=np.zeros_like(Q); D[:,0]=x*(sc-1)*ss(0.03,0.09,ax)*ss(0.0,0.10,z)*ss(1.15,1.8,r)*(1-ss(0.34,0.44,ax))*ss(2.12,2.20,y); return D   # fades out into the neck
def soften_texture(g,blob,H,hk,sigma,amount):
    """Blend the face skin's painted shading (cheekbone highlight, eye-socket and jaw shadows) toward a heavy blur. Only the texels the face triangles use
    (lips and nose tip excluded) change, and the blur only averages colours from inside that area, so nothing bleeds in from the neck, hair or ear."""
    ti=g.textures[g.materials[hk].pbrMetallicRoughness.baseColorTexture.index].source
    bv=g.bufferViews[g.images[ti].bufferView]; T=Image.open(io.BytesIO(blob[bv.byteOffset:bv.byteOffset+bv.byteLength])).convert('RGB'); n=T.size[0]; SS=2; big=n*SS
    P,UV,I=H['P'].astype(float),H['UV'],H['I']; mask=Image.new('L',(big,big),0); dr=ImageDraw.Draw(mask)
    for f in I:
        q=P[f]; c=q.mean(0); ax=abs(c[0])
        if not ((q[:,1]>2.12).all() and (q[:,1]<2.62).all() and (q[:,2]>0.0).all() and ax<0.40): continue
        if np.sqrt((ax/0.085)**2+((c[1]-2.322)/0.032)**2)<1.35: continue                 # lips
        if c[2]>0.30 and np.sqrt((ax/0.05)**2+((c[1]-2.385)/0.055)**2)<1.4: continue     # nose tip
        dr.polygon([((u%1)*big,(v%1)*big) for u,v in UV[f]],fill=255)
    mask=mask.resize((n,n),Image.BILINEAR); Mh=(np.asarray(mask)>128).astype(float)
    A=np.asarray(T).astype(float); blur=lambda x:gaussian_filter(x,sigma=(sigma,sigma,0),mode='nearest')
    num=blur(A*Mh[...,None]); den=blur(Mh[...,None])[...,0]; B=np.where(den[...,None]>1e-3,num/np.maximum(den,1e-3)[...,None],A)
    Mf=np.asarray(Image.fromarray((Mh*255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3))).astype(float)/255*Mh*amount
    out=A*(1-Mf[...,None])+B*Mf[...,None]; bio=io.BytesIO(); Image.fromarray(np.clip(out,0,255).astype(np.uint8)).save(bio,'PNG',optimize=True)
    print('texture softened: %.1f%% of texels, sigma %.0f px, amount %.2f'%(100*Mh.mean(),sigma,amount)); return {ti:bio.getvalue()}
def apply_to_glb(SRC,OUT,puff,iters,lam,taper=1.0,tex_sigma=20,tex_amount=0.75,smooth_final=40):
    g,pr,_=load(SRC); raw=open(SRC,'rb').read(); l=struct.unpack('<I',raw[12:16])[0]; sj=json.loads(raw[20:20+l]); blob=g.binary_blob()
    names=[m.name for m in g.materials]; H=pr[names.index('Material__79')]
    head=(H['P'][H['I']][:,:,1]>1.9).all(1); P=H['P'].astype(float)
    Q,F,A,fixed,inv=build(P,H['I'][head]); w=zone(Q)
    Qn=round_zone(Q,F,A,fixed,w,puff,iters,lam)
    if taper>0: Qn=Qn+np.where(fixed,0.0,1.0)[:,None]*taper_move(Qn,taper)
    deg=np.asarray(A.sum(1)).ravel(); rr=np.sqrt(((np.abs(Qn[:,0])-EYE_C[0])/EYE_R[0])**2+((Qn[:,1]-EYE_C[1])/EYE_R[1])**2)
    wz=np.where(fixed|(deg==0),0.0,zone(Qn,eye=False)*ss(1.18,1.5,rr))                                      # final pass: iron out the ripples (and the crease where the eye ring meets the rounded zone)
    for _ in range(smooth_final):
        for k in (0.5,-0.53): Qn=Qn+(k*wz)[:,None]*((A@Qn)/np.maximum(deg,1)[:,None]-Qn)
    inhead=np.zeros(len(Q),bool); inhead[np.unique(F)]=True; sel=inhead[inv]; newP=P.copy(); newP[sel]=Qn[inv[sel]]
    move=np.linalg.norm(newP-P,axis=1); print('moved: max %.4f mean(moved) %.4f; >0.01: %d'%(move.max(),move[move>1e-6].mean(),(move>0.01).sum()))
    H['P']=newP.astype(np.float32)
    N=smooth_normals(H['P'].astype(float),H['I']); ok=np.linalg.norm(N,axis=1)>0.5
    hv=H['P'][:,1]>1.9; H['N']=np.where((hv&ok)[:,None],N,H['N'])
    used=np.zeros(len(H['P']),bool); used[np.unique(H['I'])]=True
    fr=hv&used&ok&(H['P'][:,2]>0.15); t=cKDTree(H['P'][fr]); FN=H['N'][fr]
    for nm in [n for n in ('EyeMask','EyeLash') if n in names]:
        d=pr[names.index(nm)]; dist,idx=t.query(d['P'],k=8); wt=1/np.maximum(dist,1e-4)**2; nn=(FN[idx]*wt[:,:,None]).sum(1); ln=np.linalg.norm(nn,axis=1,keepdims=True)
        d['N']=np.where(ln>1e-6,nn/np.maximum(ln,1e-9),[0,0,1.0])
    for d in pr:
        if 'N' not in d: d['N']=np.tile([0,0,1.0],(len(d['P']),1))
    imgs=soften_texture(g,blob,H,names.index('Material__79'),tex_sigma,tex_amount) if tex_amount>0 else None
    print('wrote',OUT,write(sj,blob,pr,OUT,'jak-model-swap (round face)',image_override=imgs))
if __name__=='__main__':
    a=[x for x in sys.argv[1:] if not x.startswith('--')]; opt=lambda k,d:type(d)(sys.argv[sys.argv.index(k)+1]) if k in sys.argv else d
    apply_to_glb(a[0],a[1],opt('--puff',0.0004),opt('--iters',60),opt('--smooth',0.5),opt('--taper',1.6),opt('--tex-sigma',20),opt('--tex-amount',0.75),opt('--final',60))
