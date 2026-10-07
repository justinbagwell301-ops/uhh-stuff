# side by side: video crop | render crop | 50% blend, crops centred on the projected head
import json, numpy as np, sys
from PIL import Image
def proj(c,X):
    R=np.array(c['R']);t=np.array(c['t']);Xc=R@np.array(X)+t
    return c['f']*Xc[0]/Xc[2]+c.get('cx',c['W']/2), c['f']*Xc[1]/Xc[2]+c.get('cy',c['H']/2)
def sbs(frame_png, render_png, cam, scale, half=0.45, out=None, size=420):
    v=Image.open(frame_png).convert('RGB'); r=Image.open(render_png).convert('RGBA')
    r=r.resize(v.size)
    u,w=proj(cam,[0,2.5,0.15]); R=np.array(cam['R']);t=np.array(cam['t']); z=(R@np.array([0,2.5,0.15])+t)[2]
    hp=cam['f']*half/z; box=(int(u-hp),int(w-hp*1.1),int(u+hp),int(w+hp*0.9))
    vc=v.crop(box).resize((size,size)); rc=r.crop(box).resize((size,size))
    bg=Image.new('RGBA',(size,size),(40,40,40,255)); bg.alpha_composite(rc); rc2=bg.convert('RGB')
    ov=vc.copy().convert('RGBA'); ov.alpha_composite(Image.blend(Image.new('RGBA',(size,size),(0,0,0,0)),rc,0.55)); 
    s=Image.new('RGB',(size*3,size)); s.paste(vc,(0,0)); s.paste(rc2,(size,0)); s.paste(ov.convert('RGB'),(2*size,0))
    if out: s.save(out,quality=90)
    return s
if __name__=='__main__':
    cams=json.load(open(sys.argv[1])); rows=[]
    for name in sys.argv[4:]:
        fr,png=name.split(':'); rows.append(sbs(fr,sys.argv[2]+'/'+png+'.png',cams[png],1))
    H=sum(r.height for r in rows); s=Image.new('RGB',(rows[0].width,H)); y=0
    for r in rows: s.paste(r,(0,y)); y+=r.height
    s.save(sys.argv[3],quality=88)
