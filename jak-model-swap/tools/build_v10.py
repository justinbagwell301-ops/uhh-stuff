import json,struct,numpy as np,sys
from collections import Counter
from gl import load
from skel import J as JI
from writer import write
SRC=sys.argv[1] if len(sys.argv)>1 else 'v9_jak.glb'; OUT=sys.argv[2] if len(sys.argv)>2 else 'v10_jak.glb'
EYE=dict(cx=0.104,cy=2.487,a=0.036,b=0.046,lip=0.008,wall=0.012)
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
g,pr,_=load(SRC)
raw=open(SRC,'rb').read(); l=struct.unpack('<I',raw[12:16])[0]; sj=json.loads(raw[20:20+l]); blob=g.binary_blob()
names=[m.name for m in g.materials]
HEAD,MOUTH,BROWL,BROWR=JI['neckB'],JI['mouth'],JI['browL'],JI['browR']

def blend(d,idx,joint,w):
    """mix weight w of `joint` into verts idx (keeps 4 strongest)"""
    for i,wi in zip(idx,w):
        if wi<=1e-4: continue
        acc={}
        for c in range(4):
            if d['W'][i,c]>0: acc[int(d['J'][i,c])]=acc.get(int(d['J'][i,c]),0)+d['W'][i,c]*(1-wi)
        acc[joint]=acc.get(joint,0)+wi
        top=sorted(acc.items(),key=lambda t:-t[1])[:4]; s=sum(v for _,v in top)
        d['J'][i]=0; d['W'][i]=0
        for c,(k,v) in enumerate(top): d['J'][i,c]=k; d['W'][i,c]=v/s

def face_centroid_y(d):
    P,I=d['P'],d['I']; cy=P[I][:,:,1].mean(1); s=np.zeros(len(P)); n=np.zeros(len(P))
    for c in range(3): np.add.at(s,I[:,c],cy); np.add.at(n,I[:,c],1)
    return np.where(n>0,s/np.maximum(n,1),P[:,1])

LIP=2.317
def jaw_w(P,yeff):
    x,y,z=np.abs(P[:,0]),P[:,1],P[:,2]
    q=ss(0.05,0.09,x)                          # wider blend past the mouth corners
    A=1-ss(LIP-0.011-0.02*q,LIP+0.0005+0.004*q,P[:,1])   # lower lip + chin; lips are sealed so blend across the line
    N=ss(2.17,2.235,y)                         # fade under the chin into the neck
    X=1-ss(0.10,0.19,x)                        # fade at the jaw corners
    Z=ss(0.02,0.14,z)                          # back of the jaw stays with the head
    return A*N*X*Z

stats=Counter()
for k,d in enumerate(pr):
    nm=names[d['mat']]
    if nm in('Material__79',):          # Headlegs: face skin
        P=d['P']; ye=face_centroid_y(d); ye=np.where(np.abs(P[:,1]-LIP)<0.012,ye,P[:,1])
        face=(P[:,1]>2.1)&(P[:,1]<2.7)
        w=np.where(face,jaw_w(P,ye),0); idx=np.where(w>1e-3)[0]; blend(d,idx,MOUTH,w[idx]); stats['jaw skin']+=len(idx)
        # forehead skin right above each brow follows the brow a little
        for s,bj in ((1,BROWL),(-1,BROWR)):
            bx=np.array([s*0.10,2.552,0.33])
            r=np.sqrt(((P[:,0]-bx[0])/0.085)**2+((P[:,1]-bx[1])/0.035)**2)
            w=0.5*(1-ss(0.6,1.0,r))*ss(2.548,2.56,P[:,1])*(np.sign(P[:,0])==s)*(P[:,2]>0.2)
            idx=np.where(w>1e-3)[0]; blend(d,idx,bj,w[idx]); stats['brow skin']+=len(idx)
    elif nm=='Material__78':            # Teeth: lower row with the jaw
        ye=face_centroid_y(d); idx=np.where(ye<2.331)[0]; blend(d,idx,MOUTH,np.ones(len(idx))); stats['lower teeth']+=len(idx)
    elif nm=='Material__76':            # Eyebrows (+ tiny tongue bits below)
        P=d['P']
        for s,bj in ((1,BROWL),(-1,BROWR)):
            idx=np.where((P[:,1]>2.5)&(np.sign(P[:,0])==s))[0]; blend(d,idx,bj,np.ones(len(idx))); stats['brows']+=len(idx)
        idx=np.where(P[:,1]<2.4)[0]; blend(d,idx,MOUTH,np.ones(len(idx))); stats['tongue']+=len(idx)
    elif nm=='Material__51':            # Shirt: sleeve caps drape with the upper arm
        P=d['P']
        for s,arm in ((1,JI['Larm']),(-1,JI['Rarm'])):
            w=0.75*ss(0.25,0.38,s*P[:,0])*ss(1.86,1.95,P[:,1])
            idx=np.where(w>1e-3)[0]; blend(d,idx,arm,w[idx]); stats['sleeve']+=len(idx)

# ---- oval eyelid plates (replace v9 EyeMask) ----
hl=[k for k,d in enumerate(pr) if names[d['mat']]=='Material__79'][0]
H=pr[hl]; E=Counter()
for f in H['I']:
    for a,b in ((f[0],f[1]),(f[1],f[2]),(f[2],f[0])): E[tuple(sorted((a,b)))]+=1
bv=np.unique(np.array([e for e,c in E.items() if c==1]).ravel())
def plate(s):
    c=np.array([s*EYE['cx'],EYE['cy']])
    rv=bv[(s*H['P'][bv,0]>0.04)&(s*H['P'][bv,0]<0.16)&(H['P'][bv,1]>2.42)&(H['P'][bv,1]<2.56)&(H['P'][bv,2]>0.2)]
    R3=H['P'][rv]; ang=np.arctan2(R3[:,1]-c[1],R3[:,0]-c[0]); o=np.argsort(ang); R3=R3[o]; ang=ang[o]; ruv=H['UV'][rv][o]
    rad=np.linalg.norm(R3[:,:2]-c,axis=1)
    # plane fit z=ax+by+c over rim
    A_=np.c_[R3[:,0],R3[:,1],np.ones(len(R3))]; co=np.linalg.lstsq(A_,R3[:,2],rcond=None)[0]
    zf=lambda x,y: co[0]*x+co[1]*y+co[2]
    Hm=H['P']; mm=(s*Hm[:,0]>0.05)&(s*Hm[:,0]<0.15)&(Hm[:,1]>2.42)&(Hm[:,1]<2.56)&(Hm[:,2]>0.22)
    c2=np.linalg.lstsq(np.c_[Hm[mm][:,0],Hm[mm][:,1],np.ones(mm.sum())],Hm[mm][:,2],rcond=None)[0]
    zs=lambda x,y: c2[0]*x+c2[1]*y+c2[2]
    n=96; th=np.linspace(-np.pi,np.pi,n,endpoint=False)
    def per(v): return np.interp(th,np.r_[ang-2*np.pi,ang,ang+2*np.pi],np.r_[v,v,v])
    rr=per(rad); rz=per(R3[:,2]); uvu=per(ruv[:,0]); uvv=per(ruv[:,1])
    # rim point: ray from centre at the polygon radius (slightly past it, to tuck under the face edge)
    rim=np.c_[c[0]+np.cos(th)*(rr+0.002),c[1]+np.sin(th)*(rr+0.002)]
    ov=np.c_[c[0]+EYE['a']*np.cos(th),c[1]+EYE['b']*np.sin(th)]
    ro=np.linalg.norm(ov-c,axis=1); assert (ro<rr-0.003).all(),(ro-rr).max()
    ts=[0,0.15,0.35,0.6,0.85,1.0]; rows=[]
    for t in ts:
        xy=ov+(rim-ov)*t
        zl=(1-t)*zf(xy[:,0],xy[:,1])+t*rz
        zp=zs(xy[:,0],xy[:,1])
        # never dip behind the socket's surface plane (the game's eye sits behind it)
        z=np.maximum(zl,zp*(1-t**3)+zl*t**3) + EYE['lip']*(1-t)**1.5 + 0.0015
        rows.append(np.c_[xy,z])
    wall=rows[0].copy(); wall[:,2]-=EYE['wall']
    # pull the wall a touch outward so its lower edge stays hidden behind the lid
    wall[:,:2]=c+(wall[:,:2]-c)*1.04
    rows=[wall]+rows
    V=np.vstack(rows); UV=np.tile(np.c_[uvu,uvv],(len(rows),1))
    F=[]
    for r in range(len(rows)-1):
        for i in range(n):
            a=r*n+i; b=r*n+(i+1)%n; c2=(r+1)*n+i; d2=(r+1)*n+(i+1)%n
            F+= [[a,b,d2],[a,d2,c2]] if s>0 else [[a,d2,b],[a,c2,d2]]
    F=np.array(F)
    N=np.zeros_like(V); fn=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]])
    for q in range(3): np.add.at(N,F[:,q],fn)
    N/=np.linalg.norm(N,axis=1,keepdims=True)+1e-12
    if (N[:,2]<0).mean()>0.5: N=-N
    return V,UV,F,N
Vs,UVs,Fs,Ns=[],[],[],[]; off=0
for s in (1,-1):
    V,UV,F,N=plate(s); Vs.append(V); UVs.append(UV); Fs.append(F+off); Ns.append(N); off+=len(V)
V=np.vstack(Vs); m=dict(P=V,UV=np.vstack(UVs),I=np.vstack(Fs),N=np.vstack(Ns))
m['J']=np.zeros((len(V),4),np.uint8); m['J'][:,0]=HEAD; m['W']=np.zeros((len(V),4),np.float32); m['W'][:,0]=1
mask_k=[k for k,d in enumerate(pr) if names[d['mat']]=='EyeMask']
if mask_k: m['mat']=pr[mask_k[0]]['mat']; pr[mask_k[0]]=m
else: print('no EyeMask prim (static painted eyes): no eyelid plates added')
for d in pr:
    if 'N' not in d: d['N']=np.tile([0,0,1.0],(len(d['P']),1))
print(dict(stats),'plate verts',len(V))
print('wrote',OUT,write(sj,blob,pr,OUT,'jak-model-swap v10 (skeleton-fitted, face bones)'))
