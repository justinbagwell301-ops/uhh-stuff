# In-game camera from landmarks (PnP), written as a brender crop camera.
import numpy as np, cv2, json, sys
lm=json.load(open('/home/user/work/lm3d.json'))
LM3={'lensR':lm['lensR'],'gogL':lm['gogL'],'nose':lm['nose'],'irisL':[0.124,2.485,0.30],'irisR':[-0.124,2.485,0.30]}
def solve(pts,f,W=2560,H=1440,R0=None,C0=None):
    names=[k for k in pts]; X=np.array([LM3[k] for k in names],float); x=np.array([pts[k] for k in names],float)
    K=np.array([[f,0,W/2],[0,f,H/2],[0,0,1]],float)
    R0=np.diag([1.,-1,-1]) if R0 is None else R0
    C0=np.array([0,2.5,f*0.25/max(1,abs(x[0,0]-x[1,0]))]) if C0 is None else C0
    rv0,_=cv2.Rodrigues(R0); t0=(-R0@C0).reshape(3,1)
    ok,rv,tv=cv2.solvePnP(X,x,K,None,rv0,t0.copy(),useExtrinsicGuess=True,flags=cv2.SOLVEPNP_ITERATIVE)
    p,_=cv2.projectPoints(X,rv,tv,K,None); e=np.linalg.norm(p.reshape(-1,2)-x,axis=1)
    R,_=cv2.Rodrigues(rv); return R,tv.ravel(),e
def crop_cam(R,t,f,box,W=2560,H=1440):
    x0,y0,x1,y1=box
    return {'R':R.tolist(),'t':list(map(float,t)),'f':f,'W':x1-x0,'H':y1-y0,'cx':W/2-x0,'cy':H/2-y0}
