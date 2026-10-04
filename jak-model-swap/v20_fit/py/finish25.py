import sys; sys.path.insert(0,'/home/user/work/py')
import numpy as np, cv2, glbfull, facehd, tex25
def brow_recolor(png_bytes, target_rgb=(50,68,32)):
    im=cv2.imdecode(np.frombuffer(png_bytes,np.uint8),cv2.IMREAD_COLOR).astype(np.float32)
    m0=im.reshape(-1,3).mean(0); im=m0+(cv2.GaussianBlur(im,(0,0),3)-m0)*0.5   # smooth strokes, as the video's solid brows
    mean=im.reshape(-1,3).mean(0); f=np.array(target_rgb[::-1],np.float32)/mean
    return cv2.imencode('.png',np.clip(im*f,0,255).astype(np.uint8))[1].tobytes()
def finish(tag, out, preview_out, band=0.03, N=2048, brow=(50,68,32), shift=0.012, open_cx=None, gen=None):
    import os
    uvf='bake/uv_%sm.npy'%tag if os.path.exists('bake/uv_%sm.npy'%tag) else 'bake/uv_%s.npy'%tag
    img=tex25.make('%se.glb'%tag,'bake/split_%s.npz'%tag,uvf,'bake/shade_%s.npy'%tag,N=N,band=band,out='bake/tex_%s.png'%tag,shift=shift,open_cx=open_cx)
    if os.path.exists('bake/patch_%s.npy'%tag):     # dark patch for the triangles that open with the mouth
        px,py,r=np.load('bake/patch_%s.npy'%tag); cv2.circle(img,(int(px),int(py)),int(max(2,min(r-2,24))),(12,16,38),-1)
        cv2.imwrite('bake/tex_%s.png'%tag,img)
    pairs=[('%se.glb'%tag,out)]+([('%se_preview.glb'%tag,preview_out)] if preview_out else [])
    for src,dst in pairs:
        facehd.build(src,dst,'bake/split_%s.npz'%tag,uvf,img)
        M=glbfull.load(dst); M['mats']['Material__76']['image']=brow_recolor(M['mats']['Material__76']['image'],brow)
        glbfull.save(M,dst,generator=gen or 'JDJak %s (animated game eyes, video-matched face texture)'%tag)
if __name__=='__main__':
    import brows25
    if sys.argv[1].endswith('s'):
        finish(sys.argv[1],sys.argv[2],None,shift=0.0,open_cx=0.098,gen='JDJak %s (static eyes placed as in the video, video-matched face texture)'%sys.argv[1][:-1])
        brows25.tweak(sys.argv[2],sys.argv[2])
    else:
        finish(sys.argv[1],sys.argv[2],sys.argv[3])
        brows25.tweak(sys.argv[2],sys.argv[2]); brows25.tweak(sys.argv[3],sys.argv[3])
