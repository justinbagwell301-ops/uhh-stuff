import json, numpy as np, cv2
from scipy.spatial.transform import Rotation as Rot, Slerp
trk=json.load(open('/home/user/work/trk/track_final.json')); MK=json.load(open('/home/user/work/fit26/marks.json'))
M3={'eye+':[0.098,2.49,0.29],'nose':[0,2.4025,0.3553],'mouth+':[0.051,2.318,0.30],'ear+':[0.197,2.371,0.069]}
K=np.array([[6000,0,1086],[0,6000,872],[0,0,1]],float); cen=np.array([0,2.45,0.05])
def correction(k):
    names=[n for n in MK[k] if n in M3]; X=np.array([M3[n] for n in names]); x=np.array([MK[k][n] for n in names],float)
    c=trk[k]; R0=np.array(c['R']); t0=np.array(c['t']); best=None
    for dyaw in [-35,-25,-15,-5]:
        for droll in [20,35,50]:
            Rq=Rot.from_euler('yz',[dyaw,droll],degrees=True).as_matrix(); Rn=R0@Rq; tn=t0+R0@cen-Rn@cen; rv,_=cv2.Rodrigues(Rn)
            ok,rv2,tv2=cv2.solvePnP(X,x,K,None,rv.copy(),tn.reshape(3,1).copy(),useExtrinsicGuess=True,flags=cv2.SOLVEPNP_ITERATIVE)
            p,_=cv2.projectPoints(X,rv2,tv2,K,None); e=np.linalg.norm(p.reshape(-1,2)-x,axis=1)
            if best is None or e.mean()<best[0]: best=(e.mean(),rv2,tv2,e)
    Rn,_=cv2.Rodrigues(best[1]); tn=best[2].ravel()
    Rk=R0.T@Rn; ck=R0.T@(tn-t0)+Rk@cen-cen*0   # express as rotation about cen: X' = Rk (X-cen) + cen + dk
    dk=R0.T@(tn-t0) - (cen - Rk@cen)
    return Rk, dk, best[3]
side=[k for k in trk if np.arctan2(*(lambda C:(C[0],C[2]))(-np.array(trk[k]['R']).T@np.array(trk[k]['t'])-cen))>np.radians(45)]
keys=sorted([k for k in MK if k in side],key=int)
corr={k:correction(k) for k in keys}
for k in keys: print(k,'rotvec deg',np.degrees(Rot.from_matrix(corr[k][0]).as_rotvec()).round(1),'shift',corr[k][1].round(3),'resid',corr[k][2].round(1))
out=dict(trk)
newp={}
for k in keys:
    c=trk[k]; R0=np.array(c['R']); t0=np.array(c['t']); Rk,dk,_=corr[k]
    newp[int(k)]=(R0@Rk, t0+R0@(cen-Rk@cen+dk))
groups=[(1,13),(56,71),(117,131)]
for a,b in groups:
    gk=sorted(k for k in newp if a<=k<=b)
    sl=Slerp(gk,Rot.from_matrix([newp[k][0] for k in gk])); T=np.array([newp[k][1] for k in gk])
    for k in side:
        ki=int(k)
        if not (a<=ki<=b): continue
        kk=min(max(ki,gk[0]),gk[-1]); Rn=sl([kk]).as_matrix()[0]; tn=np.array([np.interp(kk,gk,T[:,j]) for j in range(3)])
        o=dict(trk[k]); o['R']=Rn.tolist(); o['t']=tn.tolist(); o['retracked']=1; out[k]=o
json.dump(out,open('/home/user/work/fit26/track26.json','w'))
# check residuals with the interpolated poses on all marked frames
for k in keys:
    c=out[k]; names=[n for n in MK[k] if n in M3]; X=np.array([M3[n] for n in names]); x=np.array([MK[k][n] for n in names],float)
    R=np.array(c['R']); t=np.array(c['t']); Xc=X@R.T+t; p=np.c_[6000*Xc[:,0]/Xc[:,2]+1086,6000*Xc[:,1]/Xc[:,2]+872]
    C=-R.T@t-cen; print(k,'yaw %.0f pitch %.0f'%(np.degrees(np.arctan2(C[0],C[2])),np.degrees(np.arctan2(C[1],np.hypot(C[0],C[2])))),'resid',np.linalg.norm(p-x,axis=1).round(1))
