# Rasterize a UV atlas: per texel triangle id + barycentrics, with padding.
import numpy as np, cv2
def rasterize(UV, N, pad=4):
    tid=np.full((N,N),-1,np.int32)
    P=UV*N; P[...,1]=N-P[...,1]   # image coords (row 0 = v=1)  -- glTF: row = v*N with v down; handled by caller
    for t in range(len(UV)):
        cv2.fillConvexPoly(tid, np.round(P[t]*16).astype(np.int32), int(t), lineType=cv2.LINE_8, shift=4)
    # padding: grow ids into empty texels
    filled=tid>=0
    for _ in range(pad):
        g=tid.copy()
        for dy,dx in ((0,1),(0,-1),(1,0),(-1,0)):
            s=np.roll(np.roll(tid,dy,0),dx,1); m=(g<0)&(s>=0); g[m]=s[m]
        tid=g
    ys,xs=np.nonzero(tid>=0); t=tid[ys,xs]
    q=np.c_[xs+0.5,ys+0.5]; a,b,c=P[t,0],P[t,1],P[t,2]
    v0=b-a; v1=c-a; v2=q-a
    d00=(v0*v0).sum(1); d01=(v0*v1).sum(1); d11=(v1*v1).sum(1); d20=(v2*v0).sum(1); d21=(v2*v1).sum(1)
    den=d00*d11-d01*d01; den=np.where(np.abs(den)<1e-12,1e-12,den)
    l1=(d11*d20-d01*d21)/den; l2=(d00*d21-d01*d20)/den; l0=1-l1-l2
    B=np.c_[l0,l1,l2]
    inside=filled[ys,xs]
    B=np.clip(B,-0.5,1.5)
    return ys,xs,t,B,inside
