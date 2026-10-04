# overlay render feature edges (from clay render) on the video frame, zoomed on the face
import numpy as np, cv2, json, sys
sys.path.insert(0,'/home/user/work/py'); import bake
def face_box(cam, half=0.3):
    u,v,z=bake.project(cam,np.array([[0,2.42,0.3]]))
    hp=cam['f']*half/z[0]; return int(u[0]-hp),int(v[0]-hp),int(u[0]+hp),int(v[0]+hp)
def run(frame, clay, tex, cam, size=500):
    v=cv2.imread(frame); c=cv2.imread(clay,cv2.IMREAD_UNCHANGED); t=cv2.imread(tex,cv2.IMREAD_UNCHANGED)
    x0,y0,x1,y1=face_box(cam)
    g=cv2.cvtColor(c[:,:,:3],cv2.COLOR_BGR2GRAY); e=cv2.Canny(g,30,80); a=c[:,:,3]>0
    sil=cv2.Canny(a.astype(np.uint8)*255,50,150)
    ov=v.copy(); ov[e>0]=(0,255,255); ov[sil>0]=(255,0,255)
    crop=lambda im: cv2.resize(im[y0:y1,x0:x1],(size,size),interpolation=cv2.INTER_AREA)
    tb=t[:,:,:3].copy(); tb[t[:,:,3]==0]=(40,40,40)
    return np.concatenate([crop(v),crop(ov),crop(tb)],1)
if __name__=='__main__':
    cams=json.load(open(sys.argv[1])); rows=[]
    for k in sys.argv[3:]:
        rows.append(run('fr/f_%03d.png'%int(k),'ig/pf_clay/p%s.png'%k,'ig/pf_tex/p%s.png'%k,cams['p'+k]))
    cv2.imwrite(sys.argv[2],np.concatenate(rows,0),[cv2.IMWRITE_JPEG_QUALITY,88])
