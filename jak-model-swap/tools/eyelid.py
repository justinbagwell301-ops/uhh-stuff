"""Eyelid plates fitted to the game's own eye meshes (from the rip)."""
import numpy as np, json
from collections import Counter

def raycast(T, x, y):
    """front-view raycast: max z of triangles T (n,3,3) at points (x,y); nan where no hit"""
    x=np.atleast_1d(x); y=np.atleast_1d(y); out=np.full(len(x),np.nan)
    a,b,c=T[:,0],T[:,1],T[:,2]
    den=(b[:,1]-c[:,1])*(a[:,0]-c[:,0])+(c[:,0]-b[:,0])*(a[:,1]-c[:,1]); ok=np.abs(den)>1e-14; den=np.where(ok,den,1)
    for i,(px,py) in enumerate(zip(x,y)):
        l1=((b[:,1]-c[:,1])*(px-c[:,0])+(c[:,0]-b[:,0])*(py-c[:,1]))/den
        l2=((c[:,1]-a[:,1])*(px-c[:,0])+(a[:,0]-c[:,0])*(py-c[:,1]))/den; l3=1-l1-l2
        m=ok&(l1>=-1e-6)&(l2>=-1e-6)&(l3>=-1e-6)
        if m.any(): out[i]=(l1*a[:,2]+l2*b[:,2]+l3*c[:,2])[m].max()
    return out

def superellipse(th,a,b,n):
    c,s=np.cos(th),np.sin(th)
    return np.c_[a*np.sign(c)*np.abs(c)**(2/n), b*np.sign(s)*np.abs(s)**(2/n)]

def boundary_loop_radius(P,I,c,th,box):
    """per-angle radius of the face's boundary (hole rim) around centre c"""
    key=np.round(P/1e-5).astype(np.int64); _,wid,inv=np.unique(key,axis=0,return_index=True,return_inverse=True); inv=inv.ravel()
    E=Counter()
    for f in inv[I]:
        for a,b in ((f[0],f[1]),(f[1],f[2]),(f[2],f[0])): E[tuple(sorted((a,b)))]+=1
    ed=np.array([e for e,k in E.items() if k==1]); Q=P[wid]
    if not len(ed): return None
    A=Q[ed[:,0]]; B=Q[ed[:,1]]
    keep=box(A)&box(B); A=A[keep]; B=B[keep]
    # ray-segment intersection per angle, nearest hit
    r=np.full(len(th),np.nan)
    for i,t in enumerate(th):
        d=np.array([np.cos(t),np.sin(t)]); e=B[:,:2]-A[:,:2]; w=A[:,:2]-c
        den=d[0]*e[:,1]-d[1]*e[:,0]; ok=np.abs(den)>1e-12; den=np.where(ok,den,1)
        s=(w[:,0]*e[:,1]-w[:,1]*e[:,0])/den; u=(w[:,0]*d[1]-w[:,1]*d[0])/den
        m=ok&(s>0)&(u>=0)&(u<=1)
        if m.any(): r[i]=s[m].min()
    return r

def build_plate(eyeT, faceT_orig, faceT_cut, rimr, c, opening, side, uvfun, lip=0.004, under=0.0015, n=128):
    """opening: (n,2) points of the oval; rimr: per-angle radius of face hole rim (after cut)"""
    th=np.linspace(-np.pi,np.pi,n,endpoint=False)
    ro=np.linalg.norm(opening-c,axis=1)
    rout=np.maximum(rimr+0.006, ro+0.006)
    # extend the lid wherever the game's eye pokes out through the face beyond the hole
    for i,t_ in enumerate(th):
        d=np.array([np.cos(t_),np.sin(t_)]); rs=np.linspace(ro[i],ro[i]+0.06,40); xy=c+np.outer(rs,d)
        ez=raycast(eyeT,xy[:,0],xy[:,1]); fz=raycast(faceT_cut,xy[:,0],xy[:,1])
        poke=~np.isnan(ez)&(np.isnan(fz)|(ez>fz-0.0005))
        if poke.any(): rout[i]=max(rout[i],rs[poke].max()+0.005)
    rout=np.maximum(rout,np.convolve(np.r_[rout[-3:],rout,rout[:3]],np.ones(7)/7,'valid'))
    outer=c+np.c_[np.cos(th),np.sin(th)]*rout[:,None]
    rows=[]; ts=[0,0.08,0.2,0.4,0.6,0.8,0.92,1.0]
    for t in ts:
        xy=opening+(outer-opening)*t
        ez=raycast(eyeT,xy[:,0],xy[:,1]); fz=raycast(faceT_orig,xy[:,0],xy[:,1])
        z=np.where(np.isnan(ez),np.nan,ez+lip)
        if t>=0.92:   # outer band: tuck just under the face surface, unless the eye is in front of the face there
            fzc=raycast(faceT_cut,xy[:,0],xy[:,1])
            tuck=~np.isnan(fzc)&(np.isnan(ez)|(ez<fzc-under-0.001))
            z=np.where(tuck,fzc-under,np.where(np.isnan(ez),np.where(np.isnan(fzc),z,fzc+0.001),ez+0.003))
        rows.append(np.c_[xy,z])
    Z=np.array([r[:,2] for r in rows])
    # fill holes (no eye / no face hit) by interpolating along each radial line
    for j in range(n):
        col=Z[:,j]; ok=~np.isnan(col)
        Z[:,j]=np.interp(np.arange(len(ts)),np.where(ok)[0],col[ok]) if ok.any() else 0
    # rise smoothly from the lid lip up to the face level, never behind the eye
    zo=Z[0].copy(); zout=Z[-1].copy()
    for i,t in enumerate(ts):
        ez=raycast(eyeT,rows[i][:,0],rows[i][:,1])
        if 0<t<0.92:
            k=min(1.0,t/0.92); k=k*k*(3-2*k)
            Z[i]=np.maximum(Z[i],zo*(1-k)+(zout+under)*k)
            Z[i]=np.where(np.isnan(ez),Z[i],np.maximum(Z[i],ez+0.003))
        rows[i][:,2]=Z[i]
    # thin inner wall going back toward the eye so the lid edge has thickness
    wall=rows[0].copy(); wall[:,2]-=0.0035; wall[:,:2]=c+(wall[:,:2]-c)*1.015
    rows=[wall]+rows
    V=np.vstack(rows); F=[]
    for r in range(len(rows)-1):
        for i in range(n):
            a=r*n+i; b=r*n+(i+1)%n; c2=(r+1)*n+i; d2=(r+1)*n+(i+1)%n
            F+= [[a,b,d2],[a,d2,c2]] if side>0 else [[a,d2,b],[a,c2,d2]]
    UV=uvfun(V)
    return V,UV,np.array(F)

def lash(plate_rows0, c, th, side, uv, top=(0.30,np.pi-0.30), width=0.0032, fwd=0.0007, n_lo=None):
    """dark band along the upper rim of the opening"""
    m=(th>top[0])&(th<top[1]); idx=np.where(m)[0]
    P=plate_rows0[idx]; tt=th[idx]
    w=width*np.sin((tt-top[0])/(top[1]-top[0])*np.pi)**0.6
    d=P[:,:2]-c; d/=np.linalg.norm(d,axis=1,keepdims=True)
    inner=P.copy(); inner[:,2]+=fwd; inner[:,:2]-=d*0.0004
    outer=P.copy(); outer[:,2]+=fwd; outer[:,:2]+=d*w[:,None]
    V=np.vstack([inner,outer]); k=len(idx); F=[]
    for i in range(k-1):
        a,b,c2,d2=i,i+1,k+i,k+i+1
        F+= [[a,d2,b],[a,c2,d2]] if side>0 else [[a,b,d2],[a,d2,c2]]
    return V,np.tile(uv,(len(V),1)),np.array(F)
