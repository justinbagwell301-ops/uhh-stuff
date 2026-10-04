import numpy as np, cv2, json, sys, time
sys.path.insert(0,'/home/user/work/py')
import bake
model,N,out=sys.argv[1],int(sys.argv[2]),sys.argv[3]
skip=set(range(101,108))
S=bake.setup(model,sys.argv[4] if len(sys.argv)>4 else 'bake/split.npz',sys.argv[5] if len(sys.argv)>5 else 'bake/uv66.npy',N)
rng=np.random.default_rng(1)
others=[p for p in S['P'] if p['mat'] not in ('Material__79','EyeMask')]
occ=bake.surface_samples(others,0.0012,rng)
print('texels',len(S['X']),'occ pts',len(occ))
import os
trk=json.load(open(os.environ.get('TRK','trk/track_final.json')))
frames=[k for k in sorted(trk,key=int) if int(k) not in skip]
nT=len(S['X']); cols=np.zeros((len(frames),nT,3),np.uint8); ws=np.zeros((len(frames),nT),np.float32)
t0=time.time()
for i,k in enumerate(frames):
    img=cv2.imread('fr/f_%03d.png'%int(k))
    q=float(np.exp(-max(0,trk[k].get('edge',2.5)-2.0)/2.0))
    c,w=bake.frame_samples(trk[k],img,S,occ)
    cols[i]=c; ws[i]=w*q
print('frames',len(frames),'time',round(time.time()-t0,1))
np.savez_compressed(out,cols=cols,ws=ws,ys=S['ys'],xs=S['xs'],t=S['t'],fallback=S['fallback'],is_eye=S['is_eye'],X=S['X'],N=S['N'],frames=np.array(frames,int))
