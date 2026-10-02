"""v16 high-resolution pass: subdivide the organic parts (skin, fur, clothes) once and upscale every texture 4x.

    python3 make_hires.py IN.glb OUT.glb jak|dax [--head N]

  jak: Headlegs is split at the neck (y=1.9). The legs/torso get one level; the head gets N more levels
       (default 0: the v15 head is already subdivided once; use --head 1 for models whose head was not).
  dax: face, head, ears, body, arms, hands, feet, chest fur and gloves get one level.
Hard parts (goggles, lenses, buckles, teeth, eyelids, brows, mouth) are left alone, since Loop subdivision would shrink them.
Open edges (material borders) are pinned in place so the pieces never crack apart. The authored vertex normals are interpolated
(not recomputed), so the shading stays as the model was designed.
Needs ESRGAN_MODELS=<folder with realesrgan-x4plus-anime.param/.bin> (see esrgan.py).
"""
import json,struct,sys,io,os,hashlib,numpy as np
from PIL import Image
from gl import load
from writer import write
from subdiv import loop_subdivide

JAK_IMAGES={'FingersToes','Arms','Shirt','Shirt2','Pants','Bandage','Bandage2','Hair','Hair2','Headlegs'}
DAX_MATERIALS={'Face','Body','HeadBack','Ears','Arms','Fingers','FeetTop','FeetBottom','ChestFur','Gloves'}
NECK_Y=1.9
CACHE=os.environ.get('HIRES_CACHE')

def subdivide_prim(d,I,levels=1):
    """Loop-subdivide the triangles I of primitive d (fixed borders, normals interpolated); returns new (P,UV,J,W,I,N) with only the used vertices."""
    used=np.unique(I); remap=-np.ones(len(d['P']),int); remap[used]=np.arange(len(used))
    P,UV,J,W,Ii,N=d['P'][used].astype(float),d['UV'][used],d['J'][used],d['W'][used],remap[I],d['N'][used].astype(float)
    for _ in range(levels): P,UV,J,W,Ii,N=loop_subdivide(P,UV,J,W,Ii,fix_boundary=True,N=N)
    return P,UV,J,W,Ii,N

def upscale_images(g,blob):
    import esrgan
    out={}
    for i,im in enumerate(g.images):
        bv=g.bufferViews[im.bufferView]; raw=blob[bv.byteOffset:bv.byteOffset+bv.byteLength]
        ck=None
        if CACHE:
            os.makedirs(CACHE,exist_ok=True); ck=os.path.join(CACHE,hashlib.sha1(raw).hexdigest()+'.png')
            if os.path.exists(ck): out[i]=open(ck,'rb').read(); continue
        src=Image.open(io.BytesIO(raw)); src.load()
        if min(src.size)<=8: big=src.convert('RGBA' if src.mode=='RGBA' else 'RGB').resize((src.width*4,src.height*4),Image.LANCZOS)
        else: big=esrgan.upscale(src)
        bio=io.BytesIO(); big.save(bio,'PNG',optimize=True); out[i]=bio.getvalue()
        if ck: open(ck,'wb').write(out[i])
        print(f'  image {i:2d} {im.name:14s} {src.size} -> {big.size}  {len(out[i])//1024} KB',flush=True)
    return out

if __name__=='__main__':
    args=[a for a in sys.argv[1:] if not a.startswith('--')]; SRC,OUT,KIND=args[:3]
    head_levels=int(sys.argv[sys.argv.index('--head')+1]) if '--head' in sys.argv else 0
    g,pr,_=load(SRC); raw=open(SRC,'rb').read(); l=struct.unpack('<I',raw[12:16])[0]; sj=json.loads(raw[20:20+l]); blob=g.binary_blob()
    img_of=lambda m:g.images[g.textures[g.materials[m].pbrMetallicRoughness.baseColorTexture.index].source].name
    t0=sum(len(d['I']) for d in pr); new=[]
    for k,d in enumerate(pr):
        name=g.materials[d['mat']].name; im=img_of(d['mat'])
        if KIND=='jak':
            if name in ('EyeMask','EyeLash') or im not in JAK_IMAGES: new.append(d); continue
            if im=='Headlegs':
                upper=(d['P'][d['I']][:,:,1]>NECK_Y).all(1)
                parts=[(d['I'][~upper],1)]+([(d['I'][upper],head_levels)] if upper.any() else [])
            else: parts=[(d['I'],1)]
        else:
            if name not in DAX_MATERIALS: new.append(d); continue
            parts=[(d['I'],1)]
        Ps,UVs,Js,Ws,Is,Ns=[],[],[],[],[],[]; off=0
        for I,lv in parts:
            if len(I)==0: continue
            if lv==0:
                used=np.unique(I); rm=-np.ones(len(d['P']),int); rm[used]=np.arange(len(used))
                P,UV,J,W,Ii,N=d['P'][used].astype(float),d['UV'][used],d['J'][used],d['W'][used],rm[I],d['N'][used]
            else: P,UV,J,W,Ii,N=subdivide_prim(d,I,lv)
            Ps.append(P); UVs.append(UV); Js.append(J); Ws.append(W); Ns.append(N); Is.append(Ii+off); off+=len(P)
        nd=dict(mat=d['mat'],P=np.vstack(Ps).astype(np.float32),UV=np.vstack(UVs),J=np.vstack(Js),W=np.vstack(Ws).astype(np.float32),N=np.vstack(Ns),I=np.vstack(Is))
        new.append(nd)
        print(f'  {name:12s} {im:12s} {len(d["I"]):5d} -> {len(nd["I"]):6d} tris')
    for d in new:
        if 'N' not in d: d['N']=np.tile([0,0,1.0],(len(d['P']),1))
    print('triangles',t0,'->',sum(len(d['I']) for d in new))
    print('upscaling textures...',flush=True)
    imgs=upscale_images(g,blob)
    print('wrote',OUT,write(sj,blob,new,OUT,'jak-model-swap v16 (high resolution)',image_override=imgs))
