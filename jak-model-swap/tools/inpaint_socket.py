"""Paint over the square eye-socket shading in Jak's face texture with smooth skin tone (mirrored texture: fixes both eyes)."""
import json,struct,sys,io,numpy as np
from PIL import Image, ImageDraw, ImageFilter
from gl import load
from writer import write
SRC,OUT=sys.argv[1],sys.argv[2]
g,pr,_=load(SRC); raw=open(SRC,'rb').read(); l=struct.unpack('<I',raw[12:16])[0]; sj=json.loads(raw[20:20+l]); blob=g.binary_blob()
names=[m.name for m in g.materials]
hk=names.index('Material__79'); H=pr[hk]; ti=g.textures[g.materials[hk].pbrMetallicRoughness.baseColorTexture.index].source
bv=g.bufferViews[g.images[ti].bufferView]; T=Image.open(io.BytesIO(blob[bv.byteOffset:bv.byteOffset+bv.byteLength])).convert('RGB')
n=T.size[0]; SS=4; big=n*SS
mask=Image.new('L',(big,big),0); dr=ImageDraw.Draw(mask)
P,UV=H['P'],H['UV']; c=np.array([0.1209,2.4855])
for f in H['I']:
    q=P[f]; ax=np.abs(q[:,0])
    r=np.sqrt(((ax-c[0])/0.075)**2+((q[:,1]-c[1])/0.085)**2)
    if (r<1).all() and (q[:,2]>0.18).all():
        dr.polygon([((u%1)*big,(v%1)*big) for u,v in UV[f]],fill=255)
# fill the inside of the ring too (the old hole / cut triangles have no UVs): convex hull of the masked UVs
from scipy.spatial import ConvexHull
ys,xs=np.nonzero(np.asarray(mask)>0)
if len(xs)>3:
    pts=np.c_[xs,ys]; hh=ConvexHull(pts); dr.polygon([tuple(p) for p in pts[hh.vertices]],fill=255)
mask=mask.resize((n,n),Image.BILINEAR).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(2.5))
M=np.asarray(mask).astype(float)/255; A=np.asarray(T).astype(float)
# harmonic (diffusion) fill from the skin around the mask
hole=M>0.02; F=A.copy(); F[hole]=A[~hole].mean(0)
for it in range(1500):
    Fp=np.pad(F,((1,1),(1,1),(0,0)),mode='edge')
    avg=(Fp[:-2,1:-1]+Fp[2:,1:-1]+Fp[1:-1,:-2]+Fp[1:-1,2:])/4
    F[hole]=avg[hole]
fill=F
out=A*(1-M[...,None])+fill*M[...,None]
img=Image.fromarray(np.clip(out,0,255).astype(np.uint8)); img.save('headlegs_inpainted.png')
Image.fromarray((M*255).astype(np.uint8)).save('socket_mask.png')
bio=io.BytesIO(); img.save(bio,'PNG')
for d in pr:
    if 'N' not in d: d['N']=np.tile([0,0,1.0],(len(d['P']),1))
print('masked texels',(M>0.5).sum(),'of',n*n)
print('wrote',OUT,write(sj,blob,pr,OUT,sj['asset'].get('generator',''),image_override={ti:bio.getvalue()}))
