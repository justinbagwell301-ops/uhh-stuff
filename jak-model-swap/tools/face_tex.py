"""Clean up Jak's face texture (Headlegs) for the new eyes and the rounder face. Run at the original 256x256 size, before make_hires.py.

 1) The eye socket: the face texture has a dark brown oval painted where the old eye hole was, and the eyelid plates take their colour from
    the UVs of the skin around them, so they pick it up. The empty area inside the ring of eye triangles is filled with smooth skin tone
    (diffusion fill from the ring) and the dark patch beside the eye is blended away.
 2) The painted bone shading (cheekbone highlight, socket and jaw shadows) is blended toward a blur. Only texels used by face triangles change,
    the blur only averages colours from inside that area (nothing bleeds in from the neck, hair or ear), and the lips and nose tip are left alone.

    python3 face_tex.py IN.glb OUT.glb [--ring 0.9] [--face 0.65] [--sigma-ring 8] [--sigma-face 5] [--below-eyes]
"""
import json,struct,sys,io,numpy as np
from PIL import Image,ImageDraw,ImageFilter
from scipy.ndimage import gaussian_filter,binary_fill_holes,binary_dilation
from gl import load
from writer import write
def opt(k,d): return type(d)(sys.argv[sys.argv.index(k)+1]) if k in sys.argv else d
def run(SRC,OUT,ring_amt=0.9,face_amt=0.65,sig_ring=8.0,sig_face=5.0,below_eyes=False):
    g,pr,_=load(SRC); raw=open(SRC,'rb').read(); l=struct.unpack('<I',raw[12:16])[0]; sj=json.loads(raw[20:20+l]); blob=g.binary_blob()
    names=[m.name for m in g.materials]; hk=names.index('Material__79'); H=pr[hk]
    ti=g.textures[g.materials[hk].pbrMetallicRoughness.baseColorTexture.index].source; bv=g.bufferViews[g.images[ti].bufferView]
    T=Image.open(io.BytesIO(blob[bv.byteOffset:bv.byteOffset+bv.byteLength])).convert('RGB'); n=T.size[0]; SS=4; big=n*SS
    P,UV,I=H['P'].astype(float),H['UV'],H['I']; eyec=np.array([0.1085,2.486])
    def raster(sel):
        m=Image.new('L',(big,big),0); dr=ImageDraw.Draw(m)
        for f in sel: dr.polygon([((u%1)*big,(v%1)*big) for u,v in UV[f]],fill=255)
        return (np.asarray(m.resize((n,n),Image.BILINEAR))>128)
    k=n/256.0; sig_ring*=k; sig_face*=k       # sigmas are given for the original 256 px texture
    ring,face=[],[]
    for f in I:
        q=P[f]; c=q.mean(0); ax=abs(c[0])
        if not ((q[:,1]>2.12).all() and (q[:,1]<2.65).all() and (q[:,2]>0.0).all() and ax<0.40): continue
        if np.sqrt((ax/0.085)**2+((c[1]-2.322)/0.032)**2)<1.35: continue                 # lips
        if c[2]>0.30 and np.sqrt((ax/0.05)**2+((c[1]-2.385)/0.055)**2)<1.4: continue     # nose tip
        if below_eyes and c[1]>2.395: continue                                          # static-eyes model: the eyes are painted into the texture, leave them
        face.append(f)
        if not below_eyes and np.hypot(ax-eyec[0],c[1]-eyec[1])<0.10: ring.append(f)
    Mr=raster(ring) if ring else np.zeros((n,n),bool); Mf=raster(face)
    hole=binary_fill_holes(Mr)&~Mr if ring else np.zeros((n,n),bool)                    # the empty area inside the ring of eye triangles
    hole=binary_dilation(hole,iterations=1) if ring else hole
    A=np.asarray(T).astype(float)
    # 1) fill the hole by diffusion from the surrounding ring texels
    F=A.copy(); hm=hole
    if hole.any(): F[hole]=A[Mr&~hole].mean(0)
    for _ in range(2500 if hole.any() else 0):
        Fp=np.pad(F,((1,1),(1,1),(0,0)),mode='edge'); avg=(Fp[:-2,1:-1]+Fp[2:,1:-1]+Fp[1:-1,:-2]+Fp[1:-1,2:])/4; F[hm]=avg[hm]
    A=np.where(hole[...,None],F,A)
    # 2) normalized blur inside the face area (+ the filled hole): strong around the eyes, lighter elsewhere
    area=(Mf|Mr|hole).astype(float)
    def nblur(x,s):
        num=gaussian_filter(x*area[...,None],sigma=(s,s,0),mode='nearest'); den=gaussian_filter(area,sigma=s,mode='nearest')
        return np.where(den[...,None]>1e-3,num/np.maximum(den,1e-3)[...,None],x)
    Bf=nblur(A,sig_face); Br=nblur(A,sig_ring)
    feather=lambda m:gaussian_filter(m.astype(float),1.0)*(area>0)
    Wr=feather(Mr|hole)*ring_amt; Wf=feather(Mf)*face_amt*(1-feather(Mr|hole))
    out=A*(1-Wr[...,None]-Wf[...,None])+Br*Wr[...,None]+Bf*Wf[...,None]
    img=Image.fromarray(np.clip(out,0,255).astype(np.uint8)); bio=io.BytesIO(); img.save(bio,'PNG',optimize=True)
    print('hole texels %d, ring %d, face %d of %d'%(hole.sum(),Mr.sum(),Mf.sum(),n*n))
    for d in pr:
        if 'N' not in d: d['N']=np.tile([0,0,1.0],(len(d['P']),1))
    print('wrote',OUT,write(sj,blob,pr,OUT,sj['asset'].get('generator',''),image_override={ti:bio.getvalue()}))
    img.resize((n*4,n*4),Image.LANCZOS).save(OUT.replace('.glb','_headlegs.png'))
if __name__=='__main__':
    a=[x for x in sys.argv[1:] if not x.startswith('--')]
    run(a[0],a[1],opt('--ring',0.9),opt('--face',0.65),opt('--sigma-ring',8.0),opt('--sigma-face',5.0),'--below-eyes' in sys.argv)
