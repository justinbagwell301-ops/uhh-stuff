"""Daxter v10: visible mouth line on the muzzle + rounder eye openings (lid plates)."""
import json,struct,sys,numpy as np
from collections import Counter
from PIL import Image
from gl import load
from writer import write
SRC,OUT=sys.argv[1],sys.argv[2]; LIDS=len(sys.argv)<4 or sys.argv[3]!='nolids'
HEAD=8                                   # sidekick-lod0 "head"
EYE=dict(cx=0.087,cy=1.130,a=0.030,b=0.042,lip=0.006,wall=0.012)
MOUTH=dict(y0=1.032,curve=0.75,half=0.112,thick=0.0050,edge=0.0015)
g,pr,_=load(SRC)
raw=open(SRC,'rb').read(); l=struct.unpack('<I',raw[12:16])[0]; sj=json.loads(raw[20:20+l]); blob=g.binary_blob()
names=[m.name for m in g.materials]
FACE=[k for k,d in enumerate(pr) if names[d['mat']]=='Face'][0]
NOSE=[k for k,d in enumerate(pr) if names[d['mat']]=='Nose'][0]
F=pr[FACE]
def normals(V,Fc):
    N=np.zeros_like(V); fn=np.cross(V[Fc[:,1]]-V[Fc[:,0]],V[Fc[:,2]]-V[Fc[:,0]])
    for q in range(3): np.add.at(N,Fc[:,q],fn)
    N/=np.linalg.norm(N,axis=1,keepdims=True)+1e-12
    if (N[:,2]<0).mean()>0.5: N=-N
    return N
def prim(V,UV,Fc,mat):
    n=len(V); J=np.zeros((n,4),np.uint8); J[:,0]=HEAD; W=np.zeros((n,4),np.float32); W[:,0]=1
    return dict(P=V,UV=UV,I=np.array(Fc),N=normals(V,np.array(Fc)),J=J,W=W,mat=mat)

# ---------- muzzle raycast (front view, +z toward camera) ----------
T=F['P'][F['I']]
def hit(x,y):
    a,b,c=T[:,0],T[:,1],T[:,2]
    den=(b[:,1]-c[:,1])*(a[:,0]-c[:,0])+(c[:,0]-b[:,0])*(a[:,1]-c[:,1])
    ok=np.abs(den)>1e-14; den=np.where(ok,den,1)
    l1=((b[:,1]-c[:,1])*(x-c[:,0])+(c[:,0]-b[:,0])*(y-c[:,1]))/den
    l2=((c[:,1]-a[:,1])*(x-c[:,0])+(a[:,0]-c[:,0])*(y-c[:,1]))/den; l3=1-l1-l2
    m=ok&(l1>=-1e-6)&(l2>=-1e-6)&(l3>=-1e-6)
    z=l1*a[:,2]+l2*b[:,2]+l3*c[:,2]; z=np.where(m,z,-9); i=z.argmax()
    n=np.cross(b[i]-a[i],c[i]-a[i]); n/=np.linalg.norm(n); n=n if n[2]>0 else -n
    return np.array([x,y,z[i]]),n

# ---------- mouth line ----------
nt=np.asarray(Image.open('tex/dax_2_nose.png').convert('RGB')).astype(float)
yy,xx=np.unravel_index(nt.sum(2).argmin(),nt.shape[:2]); duv=[(xx+0.5)/nt.shape[1],(yy+0.5)/nt.shape[0]]
xs=np.linspace(-MOUTH['half'],MOUTH['half'],61); V=[]; 
for x in xs:
    u=x/MOUTH['half']; yc=MOUTH['y0']+MOUTH['curve']*x*x
    th=MOUTH['edge']+MOUTH['thick']*np.sqrt(max(0,1-u*u))
    for y in (yc+th/2,yc-th/2):
        p,n=hit(x,y); V.append(p+n*0.0012)
V=np.array(V); Fm=[]
for i in range(len(xs)-1):
    a,b,c,d=2*i,2*i+1,2*i+2,2*i+3; Fm+=[[a,b,d],[a,d,c]]
mouth=prim(V,np.tile(duv,(len(V),1)),Fm,pr[NOSE]['mat'])
print('mouth line z',V[:,2].min().round(3),V[:,2].max().round(3),'uv',np.round(duv,3))

# ---------- eye lid plates ----------
plates=[]
if LIDS:
    P=F['P']; key=np.round(P/1e-5).astype(np.int64); _,wid,inv=np.unique(key,axis=0,return_index=True,return_inverse=True); inv=inv.ravel()
    E=Counter()
    for f in inv[F['I']]:
        for a,b in ((f[0],f[1]),(f[1],f[2]),(f[2],f[0])): E[tuple(sorted((a,b)))]+=1
    bvw=np.unique(np.array([e for e,c in E.items() if c==1]).ravel()); Q=P[wid]; QUV=F['UV'][wid]
    for s in (1,-1):
        c=np.array([s*EYE['cx'],EYE['cy']])
        sel=bvw[(s*Q[bvw,0]>0.02)&(s*Q[bvw,0]<0.16)&(Q[bvw,1]>1.05)&(Q[bvw,1]<1.24)&(Q[bvw,2]>0.05)&(Q[bvw,2]<0.2)]
        R3=Q[sel]; ang=np.arctan2(R3[:,1]-c[1],R3[:,0]-c[0]); o=np.argsort(ang); R3=R3[o]; ang=ang[o]; ruv=QUV[sel][o]
        rad=np.linalg.norm(R3[:,:2]-c,axis=1)
        co=np.linalg.lstsq(np.c_[R3[:,0],R3[:,1],np.ones(len(R3))],R3[:,2],rcond=None)[0]
        zf=lambda x,y: co[0]*x+co[1]*y+co[2]
        n=96; th=np.linspace(-np.pi,np.pi,n,endpoint=False)
        per=lambda v: np.interp(th,np.r_[ang-2*np.pi,ang,ang+2*np.pi],np.r_[v,v,v])
        rr=per(rad); rz=per(R3[:,2])
        # smooth the borrowed fur UVs around the ring so the lid doesn't streak
        k=np.ones(17)/17; sm=lambda v: np.convolve(np.r_[v[-8:],v,v[:8]],k,'valid')
        uvu=sm(sm(per(ruv[:,0]))); uvv=sm(sm(per(ruv[:,1])))
        rim=np.c_[c[0]+np.cos(th)*(rr+0.002),c[1]+np.sin(th)*(rr+0.002)]
        ov=np.c_[c[0]+EYE['a']*np.cos(th),c[1]+EYE['b']*np.sin(th)]
        gap=rr-np.linalg.norm(ov-c,axis=1); print("eye",s,"min gap",gap.min().round(4),"at deg",np.degrees(th[gap.argmin()]).round(0)); assert gap.min()>0.003
        rows=[]
        for t in (0,0.15,0.35,0.6,0.85,1.0):
            # Daxter's sockets are deep: keep the lid at the socket's front edge (rim depth at that angle, or the rim plane if further forward)
            xy=ov+(rim-ov)*t; zr=np.maximum(rz,zf(xy[:,0],xy[:,1])*(1-t)+rz*t)
            rows.append(np.c_[xy,zr+EYE['lip']*(1-t)**1.5+0.0015])
        wall=rows[0].copy(); wall[:,2]-=EYE['wall']; wall[:,:2]=c+(wall[:,:2]-c)*1.04; rows=[wall]+rows
        Vp=np.vstack(rows); UVp=np.tile(np.c_[uvu,uvv],(len(rows),1)); Fp=[]
        for r in range(len(rows)-1):
            for i in range(n):
                a=r*n+i; b=r*n+(i+1)%n; c2=(r+1)*n+i; d2=(r+1)*n+(i+1)%n
                Fp+= [[a,b,d2],[a,d2,c2]] if s>0 else [[a,d2,b],[a,c2,d2]]
        plates.append(prim(Vp,UVp,Fp,F['mat']))
    # merge both plates into one primitive
    off=len(plates[0]['P']); pl=plates[0]
    for key in ('P','UV','N','J','W'): pl[key]=np.vstack([plates[0][key],plates[1][key]])
    pl['I']=np.vstack([plates[0]['I'],plates[1]['I']+off]); plates=[pl]
    print('lid plate verts',len(pl['P']))
for d in pr:
    if 'N' not in d: d['N']=np.tile([0,0,1.0],(len(d['P']),1))
# OpenGOAL keeps one draw per material: every new part needs its own material entry,
# otherwise it replaces the Face/Nose draw that shares the material.
def newmat(src_idx,name):
    m=json.loads(json.dumps(sj['materials'][src_idx])); m['name']=name; sj['materials'].append(m); return len(sj['materials'])-1
mouth['mat']=newmat(mouth['mat'],'MouthLine')
for p in plates: p['mat']=newmat(p['mat'],'EyeLids')
pr+= [mouth]+plates
used=[p['mat'] for p in pr]; assert len(used)==len(set(used)),used
print('wrote',OUT,write(sj,blob,pr,OUT,'daxter-model-swap v10 (skeleton-fitted, mouth line, eyelids)'))
