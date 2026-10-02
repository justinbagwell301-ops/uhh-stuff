import json,struct,sys,numpy as np
from gl import load
from writer import write
from eyelid import *
from scipy.spatial import cKDTree
SRC,OUT=sys.argv[1],sys.argv[2]
EYES=json.load(open('rip_eyes.json'))
CEN=np.array([0.1209,2.4855]); A,B,NX=0.037,0.056,2.2      # opening centred on the game's iris
HEAD=6
g,pr,_=load(SRC)
raw=open(SRC,'rb').read(); l=struct.unpack('<I',raw[12:16])[0]; sj=json.loads(raw[20:20+l]); blob=g.binary_blob()
names=[m.name for m in g.materials]
hk=names.index('Material__79'); H=next(d for d in pr if d['mat']==hk)
faceT_orig=H['P'][H['I']].copy()
# --- cut the face where the new opening reaches past the old eye hole (outer side) ---
P=H['P']; keepF=[]
th=np.linspace(-np.pi,np.pi,128,endpoint=False)
def inside_cut(Q,s):
    c=np.array([s*CEN[0],CEN[1]]); d=(Q[:,:2]-c)/np.array([A+0.006,B+0.006])
    return (np.abs(d[:,0])**NX+np.abs(d[:,1])**NX<=1)&(Q[:,2]>0.15)
cut=np.zeros(len(H['I']),bool)
for s in (1,-1):
    cut|=inside_cut(P[H['I']].reshape(-1,3),s).reshape(-1,3).any(1)
print('face triangles cut',cut.sum())
H['I']=H['I'][~cut]
# --- plates ---
plates=[]; lashes=[]
tree=cKDTree(H['P'][:, :2]*[1,1])
# one even skin tone for the lids: the face's UV at the cheek just under each eye
_ct=cKDTree(H['P'])
_front=np.where((H['P'][:,2]>0.18)&(H['P'][:,1]>2.3))[0]; _ft=cKDTree(H['P'][_front])
def skinuv(V):
    # colour from the surrounding skin (the texture's socket shading is painted out afterwards)
    d,i=_ft.query(V,k=6); w=1/np.maximum(d,1e-4)**2; w/=w.sum(1,keepdims=True)
    return (H['UV'][_front][i]*w[:,:,None]).sum(1)
lashtex=names.index('Material__64'); LUV=[0.746,0.945]
for s,key in ((1,'rip_jak.glb:programmer_eye_left'),(-1,'rip_jak.glb:programmer_eye_right')):
    e=EYES[key]; eyeT=np.array(e['P'])[np.array(e['I'])]
    c=np.array([s*CEN[0],CEN[1]])
    op=c+superellipse(th,A,B,NX)
    box=lambda Q: (s*Q[:,0]>0.02)&(s*Q[:,0]<0.22)&(Q[:,1]>2.38)&(Q[:,1]<2.6)&(Q[:,2]>0.12)
    # every point of the opening must have the game's eye behind it
    gr=[c+superellipse(th,A*f+0.002,B*f+0.002,NX) for f in (1.0,0.8,0.5,0.2)]
    gp=np.vstack(gr); assert not np.isnan(raycast(eyeT,gp[:,0],gp[:,1])).any(),'opening larger than the game eye'
    rimr=boundary_loop_radius(H['P'],H['I'],c,th,box)
    assert not np.isnan(rimr).any(), np.isnan(rimr).sum()
    V,UV,F=build_plate(eyeT,faceT_orig,H['P'][H['I']],rimr,c,op,s,skinuv)
    plates.append((V,UV,F))
    row0=V[len(th):2*len(th)]   # first lid row (after the wall)
    lashes.append(lash(row0,c,th,s,LUV))
def merge(parts):
    Vs,UVs,Fs=[],[],[]; o=0
    for V,UV,F in parts: Vs.append(V); UVs.append(UV); Fs.append(F+o); o+=len(V)
    return np.vstack(Vs),np.vstack(UVs),np.vstack(Fs)
def prim(V,UV,F,mat):
    N=np.zeros_like(V); fn=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]])
    for q in range(3): np.add.at(N,F[:,q],fn)
    N/=np.linalg.norm(N,axis=1,keepdims=True)+1e-12
    if (N[:,2]<0).mean()>0.5: N=-N
    J=np.zeros((len(V),4),np.uint8); J[:,0]=HEAD; W=np.zeros((len(V),4),np.float32); W[:,0]=1
    return dict(P=V,UV=UV,I=F,N=N,J=J,W=W,mat=mat)
def newmat(src,name):
    m=json.loads(json.dumps(sj['materials'][src])); m['name']=name; sj['materials'].append(m); return len(sj['materials'])-1
mk=names.index('EyeMask'); mi=[i for i,d in enumerate(pr) if d['mat']==mk][0]
pr[mi]=prim(*merge(plates),mk)
pr.append(prim(*merge(lashes),newmat(lashtex,'EyeLash')))
for d in pr:
    if 'N' not in d: d['N']=np.tile([0,0,1.0],(len(d['P']),1))
used=[d['mat'] for d in pr]; assert len(used)==len(set(used))
sj['asset']['generator']='jak-model-swap v12'
print('wrote',OUT,write(sj,blob,pr,OUT,'jak-model-swap v12 (eyes fitted to game eye draws)'))
