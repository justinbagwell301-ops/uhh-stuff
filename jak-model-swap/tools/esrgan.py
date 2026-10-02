"""CPU Real-ESRGAN (ncnn) wrapper for the game textures.
Models come from the realesrgan-ncnn-vulkan release zip (models/*.param + *.bin); set ESRGAN_MODELS to that folder.
    pip install ncnn pillow numpy
"""
import os,numpy as np,ncnn
from PIL import Image
MODELS=os.environ.get('ESRGAN_MODELS','models')
_nets={}
def _net(name):
    if name not in _nets:
        n=ncnn.Net(); n.opt.use_vulkan_compute=False
        n.load_param(os.path.join(MODELS,name+'.param')); n.load_model(os.path.join(MODELS,name+'.bin')); _nets[name]=n
    return _nets[name]
def _run(net,rgb):
    """rgb: HxWx3 uint8 -> (4H)x(4W)x3 uint8"""
    mat=ncnn.Mat.from_pixels(np.ascontiguousarray(rgb),ncnn.Mat.PixelType.PIXEL_RGB,rgb.shape[1],rgb.shape[0])
    mat.substract_mean_normalize([0,0,0],[1/255.0]*3)
    ex=net.create_extractor(); ex.input('data',mat); _,out=ex.extract('output')
    a=np.array(out)                                   # 3,H,W floats 0..1
    return (a.transpose(1,2,0).clip(0,1)*255+0.5).astype(np.uint8)
def upscale_rgb(img,model='realesrgan-x4plus-anime',pad=8,tile=128):
    """Upscale a PIL image x4 (edge-padded and tiled so the borders and seams stay clean)."""
    net=_net(model); a=np.asarray(img.convert('RGB')); H,W=a.shape[:2]; out=np.zeros((H*4,W*4,3),np.uint8)
    ap=np.pad(a,((pad,pad),(pad,pad),(0,0)),mode='edge')
    for y in range(0,H,tile):
        for x in range(0,W,tile):
            y1,x1=min(y+tile,H),min(x+tile,W)
            t=ap[y:y1+2*pad,x:x1+2*pad]
            u=_run(net,t)
            out[y*4:y1*4,x*4:x1*4]=u[pad*4:pad*4+(y1-y)*4,pad*4:pad*4+(x1-x)*4]
    return Image.fromarray(out)
def upscale(img,model='realesrgan-x4plus-anime',scale=4):
    """x4 (or x2 via downsample) with the alpha channel (if any) upscaled separately with a sharpened Lanczos."""
    has_a=img.mode in ('RGBA','LA') or 'transparency' in img.info
    im=img.convert('RGBA'); rgb=im.convert('RGB'); alpha=im.getchannel('A')
    if has_a:                                          # don't let transparent texels' colour bleed into the opaque ones
        a=np.asarray(im).astype(float); m=a[...,3]>0
        if m.any() and not m.all():
            fill=a[m][:,:3].mean(0); a[~m,:3]=fill; rgb=Image.fromarray(a[...,:3].astype(np.uint8))
    big=upscale_rgb(rgb,model)
    if scale!=4: big=big.resize((img.width*scale,img.height*scale),Image.LANCZOS)
    if not has_a: return big
    al=alpha.resize(big.size,Image.BICUBIC); b=np.asarray(al).astype(float)
    b=np.where(b>127,np.minimum(255,127+(b-127)*3),np.maximum(0,127-(127-b)*3)).astype(np.uint8)   # keep cut-out edges crisp
    big=big.convert('RGBA'); big.putalpha(Image.fromarray(b)); return big
