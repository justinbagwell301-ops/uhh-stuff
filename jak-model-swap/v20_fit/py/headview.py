import cv2, numpy as np, json, sys
sys.path.insert(0,'/home/user/work/py'); import bake
trk=json.load(open('/home/user/work/trk/track_final.json'))
def view(k, out=None):
    c=trk[str(k)]; img=cv2.imread('/home/user/work/fr/f_%03d.png'%k)
    pts=np.array([[0,2.41,0.36],[0,2.27,0.31],[0.2,2.37,0.07],[-0.2,2.37,0.07],[0,2.75,0.3],[0.15,2.7,0.3],[-0.15,2.7,0.3]])
    u,v,z=bake.project(c,pts); m=40
    x0=int(u.min())-m; x1=int(u.max())+m; y0=int(v.min())-m; y1=int(v.max())+m
    w=max(x1-x0,y1-y0); x0=(x0+x1)//2-w//2; y0=(y0+y1)//2-w//2; x0-=x0%10; y0-=y0%10
    crop=img[max(0,y0):y0+w,max(0,x0):x0+w]; sc=2
    z_=cv2.resize(crop,(crop.shape[1]*sc,crop.shape[0]*sc),interpolation=cv2.INTER_CUBIC)
    for gg in range(0,w+1,10):
        col=(0,0,255) if (x0+gg)%50==0 else (90,90,90); cv2.line(z_,(gg*sc,0),(gg*sc,w*sc),col,1)
        if (x0+gg)%50==0: cv2.putText(z_,str(x0+gg),(gg*sc+2,12),0,0.4,(0,255,255),1)
        col=(0,0,255) if (y0+gg)%50==0 else (90,90,90); cv2.line(z_,(0,gg*sc),(w*sc,gg*sc),col,1)
        if (y0+gg)%50==0: cv2.putText(z_,str(y0+gg),(2,gg*sc-3),0,0.4,(0,255,255),1)
    cv2.putText(z_,'frame %d'%k,(10,w*sc-10),0,0.8,(255,255,0),2)
    cv2.imwrite(out or '/home/user/work/tr26/h_%03d.jpg'%k,z_,[cv2.IMWRITE_JPEG_QUALITY,92]); return x0,y0,w
if __name__=='__main__':
    for k in sys.argv[1:]: print(k,view(int(k)))
