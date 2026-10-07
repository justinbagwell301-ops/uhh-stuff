"""V19 lower-face reshape (game space). Values come from fitting the model, posed like Jak in
~120 tracked frames of the PS3 video, to his outline at every angle."""
import numpy as np
def G_(t,mu,s): return np.exp(-((t-mu)/s)**2)
def region(q):
    """cheekbones down to the collar, front/sides of the face; zero at the eyes, ears, back"""
    y=q[:,1]; z=q[:,2]; x=np.abs(q[:,0])
    return np.clip((2.425-y)/0.04,0,1)*np.clip((z+0.06)/0.08,0,1)*np.clip((0.30-x)/0.06,0,1)*np.clip((y-2.15)/0.04,0,1)
PIV=np.array([0.0,2.338,0.172])            # the game's 'mouth' (jaw hinge) joint
V19=[0.175,0.03,0.03,0.0]                  # jaw swing (rad), lower-face forward (m), jaw width (m), cheek width (m)
def field3(q,a=V19):
    th,F,Wj,Wc=a
    x=q[:,0]; ax=np.abs(x); sx=np.sign(x); y=q[:,1]; z=q[:,2]
    lat=sx*np.minimum(ax/0.12,1.0)
    d=np.zeros_like(q)
    wr=np.clip((2.37-y)/0.06,0,1)*np.clip((y-2.16)/0.04,0,1)*np.clip((z-0.02)/0.10,0,1)
    r=q[:,1:]-PIV[1:]
    c,s=np.cos(th*wr),np.sin(th*wr)
    ny=PIV[1]+c*r[:,0]+s*r[:,1]; nz=PIV[2]-s*r[:,0]+c*r[:,1]
    d[:,1]+=ny-q[:,1]; d[:,2]+=nz-q[:,2]
    d[:,2]+=F*np.clip((2.40-y)/0.08,0,1)*G_(ax,0,0.13)*np.clip((y-2.17)/0.05,0,1)
    d[:,0]+=Wj*lat*G_(y,2.29,0.05)
    d[:,0]+=Wc*lat*G_(y,2.36,0.04)
    return d*region(q)[:,None]
def smooth_normals(P,I,mask=None):
    key=np.round(P/1e-5).astype(np.int64); _,inv=np.unique(key,axis=0,return_inverse=True); inv=inv.ravel()
    fn=np.cross(P[I[:,1]]-P[I[:,0]],P[I[:,2]]-P[I[:,0]])
    acc=np.zeros((inv.max()+1,3))
    for k in range(3):
        e1=P[I[:,(k+1)%3]]-P[I[:,k]]; e2=P[I[:,(k+2)%3]]-P[I[:,k]]
        ang=np.arccos(np.clip((e1*e2).sum(1)/(np.linalg.norm(e1,axis=1)*np.linalg.norm(e2,axis=1)+1e-12),-1,1))
        fu=fn/(np.linalg.norm(fn,axis=1,keepdims=True)+1e-12)
        np.add.at(acc,inv[I[:,k]],fu*ang[:,None])
    N=acc[inv]; N/=np.linalg.norm(N,axis=1,keepdims=True)+1e-12
    return N
