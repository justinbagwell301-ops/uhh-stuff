import numpy as np, io
from PIL import Image
def textures(g):
    blob=g.binary_blob(); out=[]
    for m in g.materials:
        ti=m.pbrMetallicRoughness.baseColorTexture.index; im=g.images[g.textures[ti].source]
        bv=g.bufferViews[im.bufferView]
        out.append(np.asarray(Image.open(io.BytesIO(blob[bv.byteOffset:bv.byteOffset+bv.byteLength])).convert('RGB')).astype(np.float32))
    return out
VIEWS={'front':lambda P:(P[:,0],P[:,1],P[:,2]),            # look along -z, x right
       'back':lambda P:(-P[:,0],P[:,1],-P[:,2]),
       'right':lambda P:(-P[:,2],P[:,1],-P[:,0]),          # character's right side (-x) toward camera
       'left':lambda P:(P[:,2],P[:,1],P[:,0]),
       'top':lambda P:(P[:,0],-P[:,2],P[:,1])}
def render(prims,tex,view='front',lo=None,hi=None,size=600,poskey='P',bg=(40,40,50),hl=None,smooth=False,nkey='N'):
    allp=np.vstack([d[poskey] for d in prims])
    proj=[VIEWS[view](d[poskey]) for d in prims]
    U=np.concatenate([p[0] for p in proj]); V=np.concatenate([p[1] for p in proj])
    if lo is None: lo=(U.min(),V.min()); hi=(U.max(),V.max())
    sc=size/max(hi[0]-lo[0],hi[1]-lo[1])
    W=int((hi[0]-lo[0])*sc)+1; H=int((hi[1]-lo[1])*sc)+1
    img=np.zeros((H,W,3),np.float32); img[:]=bg; zb=np.full((H,W),-1e9)
    L=np.array([0.3,0.5,0.8]); L/=np.linalg.norm(L)
    for k,(d,(u,v,z)) in enumerate(zip(prims,proj)):
        x=(u-lo[0])*sc; y=(hi[1]-v)*sc; T=tex[d['mat']]; th,tw=T.shape[:2]
        uv=d.get('UV')
        for f in d['I']:
            xs,ys,zs=x[f],y[f],z[f]
            x0,x1=int(max(np.floor(xs.min()),0)),int(min(np.ceil(xs.max()),W-1)); y0,y1=int(max(np.floor(ys.min()),0)),int(min(np.ceil(ys.max()),H-1))
            if x1<x0 or y1<y0: continue
            den=(ys[1]-ys[2])*(xs[0]-xs[2])+(xs[2]-xs[1])*(ys[0]-ys[2])
            if abs(den)<1e-12: continue
            gx,gy=np.meshgrid(np.arange(x0,x1+1)+0.5,np.arange(y0,y1+1)+0.5)
            a=((ys[1]-ys[2])*(gx-xs[2])+(xs[2]-xs[1])*(gy-ys[2]))/den
            b=((ys[2]-ys[0])*(gx-xs[2])+(xs[0]-xs[2])*(gy-ys[2]))/den
            c=1-a-b; m=(a>=-1e-4)&(b>=-1e-4)&(c>=-1e-4)
            if not m.any(): continue
            zz=a*zs[0]+b*zs[1]+c*zs[2]
            sub=zb[y0:y1+1,x0:x1+1]; m&=zz>sub
            if not m.any(): continue
            # flat shade
            P3=d[poskey][f]; n=np.cross(P3[1]-P3[0],P3[2]-P3[0]); nn=np.linalg.norm(n)
            n=n/nn if nn>0 else n
            nv=np.array(VIEWS[view](n[None])).ravel()
            sh=0.45+0.55*abs(nv@L)
            if smooth and nkey in d:
                Nv=np.array(VIEWS[view](d[nkey][f])).T            # (3 verts,3)
                pn=a[...,None]*Nv[0]+b[...,None]*Nv[1]+c[...,None]*Nv[2]
                pn/=np.linalg.norm(pn,axis=-1,keepdims=True)+1e-9
                sh=(0.45+0.55*np.abs(pn@L))[...,None]
            else: sh=np.full(m.shape+(1,),sh)
            if uv is not None:
                tu=a*uv[f[0],0]+b*uv[f[1],0]+c*uv[f[2],0]; tv=a*uv[f[0],1]+b*uv[f[1],1]+c*uv[f[2],1]
                px=T[(np.mod(tv,1)*th).astype(int).clip(0,th-1),(np.mod(tu,1)*tw).astype(int).clip(0,tw-1)]
            else: px=np.full(m.shape+(3,),200.)
            if hl is not None and k in hl: px=px*0.5+np.array(hl[k])*0.5
            sub[m]=zz[m]; img[y0:y1+1,x0:x1+1][m]=(px*sh)[m]
    return Image.fromarray(img.clip(0,255).astype(np.uint8)),(lo,hi,sc)
