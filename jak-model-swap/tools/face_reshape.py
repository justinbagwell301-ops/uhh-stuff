"""Reshape Jak's lower face toward the launcher video: rounder cheeks/jaw, small chin, small nose, slight pout.
Everything from just under the eyes upward is left untouched (the eyelids are fitted to the game's eyes)."""
import json,struct,sys,numpy as np
from gl import load
from writer import write
SRC,OUT=sys.argv[1],sys.argv[2]
K=dict(widen=0.38, cheek_fwd=0.020, nose=0.45, nose_up=0.005, pout=0.005, chin_back=0.008, chin_up=0.28, nose_narrow=0.18)
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def bump(p,c,r):
    d=np.sqrt((((p-np.array(c))/np.array(r))**2).sum(1)); return np.clip(1-d,0,1)**2*(3-2*np.clip(1-d,0,1))
def field(P):
    x,y,z=P[:,0],P[:,1],P[:,2]; ax=np.abs(x); sx=np.sign(x); D=np.zeros_like(P)
    top=1-ss(2.375,2.405,y)                       # nothing moves at/above the lower eyelids
    zf=ss(-0.04,0.10,z)                           # back of the head/neck stays
    # 1) wider, rounder lower face: push the sides out, most around the mouth/cheek line, less at the chin, none at the neck
    # scale of the face width by height: round cheeks under the eyes, narrowing smoothly into a rounded chin
    Y=[2.18,2.22,2.25,2.28,2.31,2.34,2.37,2.40,2.42]; S=[1.0,1.0,1.06,1.16,1.24,1.22,1.12,1.03,1.0]
    sc=np.interp(y,Y,S)
    ramp=ss(0.025,0.08,ax)
    D[:,0]+=x*(sc-1)*ramp*zf*(1-ss(0.24,0.30,ax))
    # 2) fuller cheeks: forward bulge below the eyes, either side of the nose
    for s in (1,-1):
        b=bump(P,[s*0.12,2.355,0.30],[0.08,0.06,0.13])*top
        D[:,2]+=K['cheek_fwd']*b; D[:,0]+=s*0.004*b
    # 3) small, softer nose: pull the tip back toward the face and up a touch
    nb=bump(P,[0,2.38,0.37],[0.045,0.04,0.05])*top
    D[:,2]-=K['nose']*np.clip(z-0.335,0,None)*nb/np.maximum(nb.max(),1e-9)*(nb>0)
    D[:,1]+=K['nose_up']*nb
    # 4) slight pout on the lower lip
    D[:,2]+=K['pout']*bump(P,[0,2.307,0.33],[0.045,0.014,0.04])
    # 0) shorter chin: lift everything below the mouth toward it, fading out down the neck
    lift=np.where(y<2.30,K['chin_up']*(2.30-np.clip(y,2.215,2.30)),0)*ss(2.12,2.21,y)*zf
    D[:,1]+=lift
    # 3b) narrower nose
    D[:,0]-=K['nose_narrow']*x*nb
    # 5) small chin: tuck the chin tip back and round it
    D[:,2]-=K['chin_back']*bump(P,[0,2.235,0.33],[0.07,0.05,0.06])
    return D
g,pr,_=load(SRC)
raw=open(SRC,'rb').read(); l=struct.unpack('<I',raw[12:16])[0]; sj=json.loads(raw[20:20+l]); blob=g.binary_blob()
names=[m.name for m in g.materials]
HEADPARTS={'Material__79','Material__78','Material__76','EyeMask','EyeLash','Material__77'}   # face skin, teeth, brows(+tongue), lids, lash, earrings
for d in pr:
    if names[d['mat']] in HEADPARTS:
        P=d['P'].astype(float); Dv=field(P)
        if names[d['mat']]=='Material__79': Dv*=((P[:,1]>2.17)&(P[:,1]<2.62))[:,None]   # face only (legs share this texture)
        newP=P+Dv
        if 'N' in d and np.abs(Dv).max()>0:
            # keep the original smoothing, but turn each normal by how much the surface around it turned
            key=np.round(P/1e-5).astype(np.int64); _,inv=np.unique(key,axis=0,return_inverse=True); inv=inv.ravel()
            def sm(Q):
                fn=np.cross(Q[d['I'][:,1]]-Q[d['I'][:,0]],Q[d['I'][:,2]]-Q[d['I'][:,0]]); acc=np.zeros((inv.max()+1,3))
                for c in range(3): np.add.at(acc,inv[d['I'][:,c]],fn)
                acc/=np.linalg.norm(acc,axis=1,keepdims=True)+1e-12; return acc[inv]
            N=d['N']+(sm(newP)-sm(P)); d['N']=N/(np.linalg.norm(N,axis=1,keepdims=True)+1e-12)
        d['P']=newP.astype(np.float32)
        print(names[d['mat']],'max move',np.abs(Dv).max(0).round(4))
for d in pr:
    if 'N' not in d: d['N']=np.tile([0,0,1.0],(len(d['P']),1))
print('wrote',OUT,write(sj,blob,pr,OUT,'jak-model-swap v14 (face reshaped)'))
