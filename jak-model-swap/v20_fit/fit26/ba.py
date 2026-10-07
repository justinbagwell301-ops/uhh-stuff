import json, numpy as np, cv2, sys
from scipy.optimize import least_squares
sys.path.insert(0,'/home/user/work/py'); import bake
trk=json.load(open('/home/user/work/trk/track_final.json')); MK=json.load(open('/home/user/work/fit26/marks.json'))
FIX={'eye+':[0.098,2.49,0.29],'eye-':[-0.098,2.49,0.29],'lens':[-0.147,2.6675,0.368],'gog':[0.122,2.693,0.3629]}
MODEL={'nose':[0,2.4025,0.3553],'mouth+':[0.051,2.318,0.30],'ear+':[0.197,2.371,0.069]}
frames=list(MK)
def pts(p):
    n=[0,p[0],p[1]]; m=p[2:5]; r=p[5:8]
    d=dict(FIX); d['nose']=n; d['mouth+']=m; d['mouth-']=[-m[0],m[1],m[2]]; d['ear+']=r; d['ear-']=[-r[0],r[1],r[2]]
    return {k:np.array(v,float) for k,v in d.items()}
def pose0(k):
    c=trk[k]; R=np.array(c['R']); rv,_=cv2.Rodrigues(R); return np.r_[rv.ravel(),np.array(c['t'])]
def init_side_fix(k, P):
    # side frames were tracked with far-side landmarks: start from a PnP on the visible-side marks
    obs=MK[k]; names=[n for n in obs if n in P]; X=np.array([P[n] for n in names]); x=np.array([obs[n] for n in names],float)
    K=np.array([[6000,0,2172/2],[0,6000,1744/2],[0,0,1]],float); p=pose0(k)
    if len(names)>=4:
        ok,rv,tv=cv2.solvePnP(X,x,K,None,p[:3].reshape(3,1).copy(),p[3:].reshape(3,1).copy(),useExtrinsicGuess=True,flags=cv2.SOLVEPNP_ITERATIVE)
        return np.r_[rv.ravel(),tv.ravel()]
    return p
def proj(pose,X):
    R,_=cv2.Rodrigues(pose[:3]); Xc=X@R.T+pose[3:]
    return np.c_[6000*Xc[:,0]/Xc[:,2]+1086,6000*Xc[:,1]/Xc[:,2]+872]
def run(prior=0.0):
    p0=np.r_[MODEL['nose'][1:],MODEL['mouth+'],MODEL['ear+']]
    P=pts(p0); poses=[init_side_fix(k,P) if 'eye-' not in MK[k] else pose0(k) for k in frames]
    x0=np.r_[p0,np.concatenate(poses)]
    def res(x):
        P=pts(x[:8]); r=[]
        for i,k in enumerate(frames):
            pose=x[8+6*i:14+6*i]; names=list(MK[k]); X=np.array([P[n] for n in names]); obs=np.array([MK[k][n] for n in names],float)
            r.append((proj(pose,X)-obs).ravel())
        r.append(prior*(x[:8]-p0)*600)
        return np.concatenate(r)
    s=least_squares(res,x0,loss='soft_l1',f_scale=6)
    return s, pts(s.x[:8]), res
if __name__=='__main__':
    s,P,res=run(0.02)
    r=res(s.x)[:-8].reshape(-1,2); print('median reproj px',np.median(np.linalg.norm(r,axis=1)).round(1),'max',np.linalg.norm(r,axis=1).max().round(1))
    for k in ['nose','mouth+','ear+']: print(k,'video',P[k].round(3),'model',np.array(MODEL[k]))
    i=0
    for k in frames:
        pose=s.x[8+6*i:14+6*i]; R,_=cv2.Rodrigues(pose[:3]); C=-R.T@pose[3:]; d=C-np.array([0,2.45,0.05])
        print(k,'yaw %.0f pitch %.0f'%(np.degrees(np.arctan2(d[0],d[2])),np.degrees(np.arctan2(d[1],np.hypot(d[0],d[2])))),end=' | '); i+=1
    json.dump({'P':{k:v.tolist() for k,v in P.items()},'poses':{k:s.x[8+6*i:14+6*i].tolist() for i,k in enumerate(frames)}},open('/home/user/work/fit26/ba.json','w'))
