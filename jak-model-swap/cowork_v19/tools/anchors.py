import numpy as np, cv2, json, sys
sys.path.insert(0,'/root/w2/trk')
import tk
pr=tk.load_prims('/root/w2/v19.glb'); C=tk.C; eye=C[C[:,6]==1]
L3={'lens':pr['Material__57']['P'].mean(0),'gog2':pr['Material__56']['P'].mean(0),'eyeR':eye[eye[:,0]<0,:3].mean(0),'eyeL':eye[eye[:,0]>0,:3].mean(0)}
LM={268:{'lens':(234,281),'gog2':(327,280),'eyeR':(257,348),'eyeL':(323,350)},
    648:{'lens':(247,282),'gog2':(342,285),'eyeR':(268,352),'eyeL':(337,350)},
    788:{'lens':(188,322),'gog2':(260,287),'eyeR':(236,373),'eyeL':(290,357)}}
K=np.array([[tk.FOC,0,tk.W/2],[0,tk.FOC,tk.H/2],[0,0,1.0]])
out={}
for v,lm in LM.items():
    names=list(lm); P3=np.array([L3[k] for k in names]); P2=np.array([lm[k] for k in names],float)*2
    ok,rv,tv=cv2.solvePnP(P3,P2,K,None,flags=cv2.SOLVEPNP_SQPNP)
    p,c=tk.fit(v,np.r_[rv.ravel(),tv.ravel()]); print(v,round(c,2),tk.quality(v,p),flush=True); out[v]=p.tolist()
# profile anchors: search rotations around the near eye
R0,t0=tk.Rt(np.array(out[788])); eyeL=L3['eyeL']; z0=(eyeL@R0.T+t0)[2]
def pose_from(Rm,uv,z):
    x=(uv[0]/tk.S-tk.W/2)/tk.FOC; y=(uv[1]/tk.S-tk.H/2)/tk.FOC; t=np.array([x*z,y*z,z])-Rm@eyeL
    return np.r_[cv2.Rodrigues(Rm)[0].ravel(),t]
for v,e in [(8,(223,363)),(388,(218,362)),(748,(220,360))]:
    c=tk.make_cost(v,8,use_lens=False); cands=[]
    for yaw in np.radians(np.arange(-100,101,10)):
        for pitch in np.radians(np.arange(-40,41,10)):
            for roll in np.radians(np.arange(-30,31,10)):
                Rm=cv2.Rodrigues(np.array([0,0,roll]))[0]@cv2.Rodrigues(np.array([pitch,0,0.]))[0]@cv2.Rodrigues(np.array([0,yaw,0.]))[0]@R0
                for zs in (0.9,1.0,1.1):
                    p=pose_from(Rm,e,z0*zs); cands.append((c(p),p))
    cands.sort(key=lambda a:a[0]); best=None
    for _,p in cands[:12]:
        p2,cc=tk.fit(v,p)
        if best is None or cc<best[0]: best=(cc,p2)
    print(v,round(best[0],2),tk.quality(v,best[1]),flush=True); out[v]=best[1].tolist()
json.dump({str(k):v for k,v in out.items()},open('/root/w2/trk/anchors.json','w'))
