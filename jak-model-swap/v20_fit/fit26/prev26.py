import cv2, numpy as np, json, sys, subprocess
sys.path.insert(0,'/home/user/work/py'); import bake
TRK=json.load(open('/home/user/work/fit26/track26.json'))
def render(glbp, frames, out, mode='flat'):
    cams={'p'+k:{kk:TRK[k][kk] for kk in ['R','t','f','W','H']} for k in frames}
    json.dump(cams,open('/tmp/p26cams.json','w'))
    subprocess.run(['python3','/home/user/work/py/brender.py',glbp,'/tmp/p26cams.json',out,'1',mode],capture_output=True)
def crop(img,cam,size=330,half=0.3,cen=(0.02,2.42,0.15)):
    u,v,z=bake.project(cam,np.array([cen])); hp=int(cam['f']*half/z[0]); x0,y0=int(u[0])-hp,int(v[0])-hp
    if img.shape[2]==4:
        a=img[:,:,3:]/255.0; img=(img[:,:,:3]*a+np.array([60,60,60])*(1-a)).astype(np.uint8)
    H,W=img.shape[:2]; pad=np.full((H+4*hp,W+4*hp,3),60,np.uint8); pad[2*hp:2*hp+H,2*hp:2*hp+W]=img
    return cv2.resize(pad[y0+2*hp:y0+4*hp,x0+2*hp:x0+4*hp],(size,size),interpolation=cv2.INTER_AREA)
def grid(models, labels, frames, out, size=330):
    for i,(g,mode) in enumerate(models): render(g,frames,'/tmp/p26_%d'%i,mode)
    hdr=np.full((40,size*(len(models)+1),3),20,np.uint8)
    for q,l in enumerate(['PS3 launcher video']+labels): cv2.putText(hdr,l,(8+q*size,28),0,0.65,(255,255,255),2)
    rows=[hdr]
    for k in frames:
        cam=TRK[k]; t=[crop(cv2.imread('/home/user/work/fr/f_%03d.png'%int(k)),cam,size)]
        for i in range(len(models)): t.append(crop(cv2.imread('/tmp/p26_%d/p%s.png'%(i,k),cv2.IMREAD_UNCHANGED),cam,size))
        rows.append(np.concatenate(t,1))
    cv2.imwrite(out,np.concatenate(rows,0),[cv2.IMWRITE_JPEG_QUALITY,90])
