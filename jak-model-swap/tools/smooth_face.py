"""Smooth Jak's face: take the face skin's own low-pass (Taubin smoothing, so it doesn't shrink) and blend it in under a mask.
Removes the cheekbone crest, the jaw-corner 'wings' and the flat angular planes while keeping the eyes (pinned, so the eyelids still fit),
the neck seam, the ears and (partly) the lips and nose tip.

    python3 smooth_face.py IN.glb OUT.glb [--strength 0.9] [--iters 120] [--cheek 1.6] [--jaw 0]

Run it on a Jak glb after make_hires.py (works on the main and the static-eyes model).
Head normals are recomputed afterwards (smooth, welded by position) and the eyelids take the skin's normals.
"""
import json,struct,sys,numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
from gl import load
from writer import write
from subdiv import smooth_normals
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
EYE_C=0.115,2.4855; EYE_R=0.07,0.08           # ellipse hugging the eyelid plates
ZRAMP=(-0.02,0.10)                            # smoothing fades in over this z range (front of the head); a short ramp leaves a ridge along the jaw where smoothed and unsmoothed skin meet
def masks(Q):
    """(face, cheek) blend masks in 0..1 for welded positions Q."""
    x,y,z=Q[:,0],Q[:,1],Q[:,2]; ax=np.abs(x)
    face=ss(ZRAMP[0],ZRAMP[1],z)*ss(2.12,2.24,y)*(1-ss(2.50,2.58,y))*(1-ss(0.36,0.48,ax))   # face only: front, above the neck, below the brow line, inside the ears
    r=np.sqrt(((ax-EYE_C[0])/EYE_R[0])**2+((y-EYE_C[1])/EYE_R[1])**2)
    eye=ss(1.15,1.8,r)                                                          # eyes stay put
    rl=np.sqrt((ax/0.085)**2+((y-2.322)/0.032)**2)
    lips=0.25+0.75*ss(0.9,1.5,rl)                                               # lips: keep most of their shape
    rn=np.sqrt((ax/0.05)**2+((y-2.385)/0.055)**2)*(z>0.30)+9*(z<=0.30)
    nose=0.3+0.7*ss(0.9,1.5,rn)                                                 # nose tip
    cheek=ss(0.06,0.12,ax)*(1-ss(0.27,0.35,ax))*ss(2.22,2.29,y)*(1-ss(2.45,2.51,y))*ss(0.0,0.10,z)   # cheekbone + jaw corner, each side
    return face*eye*lips*nose, cheek*eye*lips
def taubin(Q,A,fixed,iters,lam=0.5,mu=-0.53):
    deg=np.asarray(A.sum(1)).ravel(); free=~fixed&(deg>0); Q=Q.copy()
    for _ in range(iters):
        for k in (lam,mu):
            avg=(A@Q)/np.maximum(deg,1)[:,None]; Q[free]+=k*(avg[free]-Q[free])
    return Q
# width profile: the cheekbones were the widest point of the face (just under the eyes) and the face then dropped steeply to a narrow jaw.
# Scale x by height: a slightly narrower cheekbone peak, fuller lower cheeks and jaw, so the taper is gentle and round.
PROFILE_Y=[2.20,2.235,2.265,2.295,2.325,2.355,2.385,2.415,2.445]
PROFILE_S=[1.00,1.03,1.10,1.18,1.09,0.965,0.945,0.97,1.00]
def profile_move(Q,k):
    x,y,z=Q[:,0],Q[:,1],Q[:,2]; ax=np.abs(x)
    sc=1+(np.interp(y,PROFILE_Y,PROFILE_S)-1)*k
    D=np.zeros_like(Q); D[:,0]=x*(sc-1)*ss(0.04,0.10,ax)*ss(-0.02,0.10,z)*(1-ss(0.30,0.40,ax))
    return D
def smooth_face(P,I,strength=0.9,iters=120,cheek=1.6,jaw=0):
    """P: unwelded positions, I: head triangles. Returns the new positions for all P."""
    key=np.round(P/1e-5).astype(np.int64); _,first,inv=np.unique(key,axis=0,return_index=True,return_inverse=True); inv=inv.ravel()
    Q=P[first].astype(float); n=len(Q); F=inv[I]
    E=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]); lo=E.min(1); hi=E.max(1)
    ek=lo.astype(np.int64)*n+hi; u,cnt=np.unique(ek,return_counts=True)
    ul,uh=u//n,u%n; fixed=np.zeros(n,bool); b=cnt!=2; fixed[ul[b]]=True; fixed[uh[b]]=True      # open edges (neck cut) and non-manifold edges stay
    A=sp.coo_matrix((np.ones(len(u)),(ul,uh)),shape=(n,n)); A=(A+A.T).tocsr()
    m,mc=masks(Q); m[fixed]=0; mc[fixed]=0
    Q=Q+mc[:,None]*profile_move(Q,cheek)            # reshape the cheek/jaw profile first, then smooth over it
    Qb=taubin(Q,A,fixed,iters)
    Qn=Q+(m*strength)[:,None]*(Qb-Q)
    if jaw>0:                                      # extra smoothing over the jaw line, where a widened cheek meets the jaw underside
        x_,y_,z_=Qn[:,0],Qn[:,1],Qn[:,2]; ax_=np.abs(x_)
        mj=ss(2.10,2.17,y_)*(1-ss(2.34,2.40,y_))*ss(-0.02,0.08,z_)*(1-ss(0.30,0.40,ax_))*ss(0.02,0.07,ax_); mj[fixed]=0
        Qj=taubin(Qn,A,fixed,jaw); Qn=Qn+mj[:,None]*(Qj-Qn)
    inhead=np.zeros(n,bool); inhead[np.unique(F)]=True
    out=P.astype(float).copy(); sel=inhead[inv]; out[sel]=Qn[inv[sel]]
    return out,m[inv],np.linalg.norm(out-P,axis=1)
if __name__=='__main__':
    a=[x for x in sys.argv[1:] if not x.startswith('--')]; SRC,OUT=a[0],a[1]
    if '--zramp' in sys.argv: i_=sys.argv.index('--zramp'); ZRAMP=(float(sys.argv[i_+1]),float(sys.argv[i_+2])); a=[x for x in a if x not in (sys.argv[i_+1],sys.argv[i_+2])]; SRC,OUT=a[0],a[1]
    opt=lambda k,d:type(d)(sys.argv[sys.argv.index(k)+1]) if k in sys.argv else d
    strength,iters,cheek,jaw=opt('--strength',0.9),opt('--iters',120),opt('--cheek',1.6),opt('--jaw',0)
    g,pr,_=load(SRC); raw=open(SRC,'rb').read(); l=struct.unpack('<I',raw[12:16])[0]; sj=json.loads(raw[20:20+l]); blob=g.binary_blob()
    names=[m.name for m in g.materials]; H=pr[names.index('Material__79')]
    head=(H['P'][H['I']][:,:,1]>1.9).all(1)
    newP,m,move=smooth_face(H['P'],H['I'][head],strength,iters,cheek,jaw)
    print('face vertices moved: max %.4f, mean (moved) %.4f, over 0.01: %d'%(move.max(),move[move>1e-6].mean(),(move>0.01).sum()))
    H['P']=newP.astype(np.float32)
    # normals: smooth on the head skin, eyelids copy the nearest skin normals (same as v15's finish_normals)
    N=smooth_normals(H['P'].astype(float),H['I']); ok=np.linalg.norm(N,axis=1)>0.5
    hv=H['P'][:,1]>1.9; H['N']=np.where((hv&ok)[:,None],N,H['N'])
    used=np.zeros(len(H['P']),bool); used[np.unique(H['I'])]=True
    fr=hv&used&ok&(H['P'][:,2]>0.15); t=cKDTree(H['P'][fr]); FN=H['N'][fr]
    for nm in [n for n in ('EyeMask','EyeLash') if n in names]:
        d=pr[names.index(nm)]; dist,idx=t.query(d['P'],k=8); w=1/np.maximum(dist,1e-4)**2; nn=(FN[idx]*w[:,:,None]).sum(1); ln=np.linalg.norm(nn,axis=1,keepdims=True)
        d['N']=np.where(ln>1e-6,nn/np.maximum(ln,1e-9),[0,0,1.0])
    for d in pr:
        if 'N' not in d: d['N']=np.tile([0,0,1.0],(len(d['P']),1))
    print('wrote',OUT,write(sj,blob,pr,OUT,'jak-model-swap v17 (smooth face)'))
