import cv2, numpy as np, json, sys
sys.path.insert(0,'/home/user/work/py'); import edgeov
def crop(path,cam,size=360,half=0.3):
    im=cv2.imread(path,cv2.IMREAD_UNCHANGED); x0,y0,x1,y1=edgeov.face_box(cam,half)
    if im.shape[2]==4:
        a=im[:,:,3:]/255.0; im=(im[:,:,:3]*a+np.array([60,60,60])*(1-a)).astype(np.uint8)
    return cv2.resize(im[y0:y1,x0:x1],(size,size),interpolation=cv2.INTER_AREA)
def grid(rows_spec, labels, out, size=360):
    rows=[]
    hdr=np.full((40,size*len(labels),3),20,np.uint8)
    for q,l in enumerate(labels): cv2.putText(hdr,l,(10+q*size,28),0,0.7,(255,255,255),2)
    rows.append(hdr)
    for paths,cam in rows_spec: rows.append(np.concatenate([crop(p,cam,size) for p in paths],1))
    cv2.imwrite(out,np.concatenate(rows,0),[cv2.IMWRITE_JPEG_QUALITY,90])
if __name__=='__main__':
    cf=json.load(open('ig/ps3front.json')); cs=json.load(open('ig/ps3side.json'))
    W='/home/user/work/'
    spec=[([W+'fr/f_%03d.png'%int(k),W+'ig/pf24_flat/p%s.png'%k,W+'ig/pf_v25_preview_flat/p%s.png'%k,W+'ig/pf_v25s_flat/p%s.png'%k],cf['p'+k]) for k in ['52','109','46','60']]
    grid(spec,['PS3 launcher video','v24 (before)','v25 animated eyes*','v25 static eyes'],W+'pkg25prev/1_face_video_v24_v25.jpg')
