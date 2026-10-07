"""Apply the same V19 lower-face change to the Blender OBJ (obj units), using the exact obj->game
mapping recovered from the v18 OBJ/GLB pair."""
import numpy as np, sys
sys.path.insert(0,'/root/w2/src')
from glbio import read
from lowface import field3
from scipy.spatial import cKDTree
OBJ,GLB,OUT=sys.argv[1:4]
lines=open(OBJ).read().split('\n')
V=[];VT=[];vidx=[];F={};cur=None
for i,l in enumerate(lines):
    if l.startswith('v '): vidx.append(i); V.append([float(x) for x in l.split()[1:4]])
    elif l.startswith('vt '): VT.append([float(x) for x in l.split()[1:3]])
    elif l.startswith('g '): cur=l[2:].strip(); F.setdefault(cur,[])
    elif l.startswith('f '): F[cur].append([tuple(int(t)-1 if t else -1 for t in (s.split('/')+['',''])[:2]) for s in l.split()[1:]])
V=np.array(V); VT=np.array(VT)
J,BIN,acc,put=read(GLB)
prim={J['materials'][p['material']]['name']:p for p in J['meshes'][0]['primitives']}
gP=acc(prim['Material__79']['attributes']['POSITION']).astype(float); gUV=acc(prim['Material__79']['attributes']['TEXCOORD_0']).astype(float)
hm=gP[:,1]>1.5; gP=gP[hm]; gUV=gUV[hm]
pairs=sorted(set((v,t) for f in F['HeadLegs'] for v,t in f))
pv=np.array([p[0] for p in pairs]); puv=np.array([[VT[t][0],1-VT[t][1]] for _,t in pairs])
tree=cKDTree(gUV); d,j=tree.query(puv,k=4)
# choose among the UV-matches the one consistent with a rough similarity (head ~0.055 m per obj unit)
X=[];Y=[]
for k in range(len(pairs)):
    ok=d[k]<1e-5
    if ok.sum()==1: X.append(V[pv[k]]); Y.append(gP[j[k][ok][0]])
X=np.array(X);Y=np.array(Y)
for it in range(5):
    A=np.linalg.lstsq(np.c_[X,np.ones(len(X))],Y,rcond=None)[0]
    r=np.linalg.norm(np.c_[X,np.ones(len(X))]@A-Y,axis=1); keep=r<max(3*np.median(r),1e-4); X,Y=X[keep],Y[keep]
print('affine fit on',len(X),'pairs, residual mean %.2e max %.2e'%(r[keep].mean(),r[keep].max()))
M=A[:3].T; t=A[3]; Minv=np.linalg.inv(M)
def tog(P): return P@M.T+t
# which obj vertices move: head skin (game y>2.0 for HeadLegs), sideburn locks (Straps2, y>2.32), teeth
mv=set()
for f in F['HeadLegs']:
    for v,_ in f: mv.add(v)
mv=np.array(sorted(mv)); mv=mv[tog(V[mv])[:,1]>2.0]
sb=np.array(sorted(set(v for f in F['Straps2'] for v,_ in f))); sb=sb[tog(V[sb])[:,1]>2.32]
te=np.array(sorted(set(v for f in F['Teeth'] for v,_ in f)))
idx=np.unique(np.r_[mv,sb,te])
dq=field3(tog(V[idx])); V[idx]+=dq@Minv.T
print('moved',int((np.abs(dq).sum(1)>0).sum()),'verts, max %.1f mm (game)'%(np.abs(dq).max()*1000))
for k,i in enumerate(vidx):
    rest=lines[i].split()[4:]
    lines[i]='v %.6f %.6f %.6f'%tuple(V[k])+(' '+' '.join(rest) if rest else '')
open(OUT,'w').write('\n'.join(lines))
