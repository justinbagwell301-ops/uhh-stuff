# gridded zoom views of the lower head for hand tracing (full-res pixel grid)
import cv2, numpy as np, json, sys
sys.path.insert(0,'/home/user/work/py'); import bake
trk=json.load(open('/home/user/work/fit26/track26.json'))
def view(k, half=0.24, sc=None, out=None, centre=(0.0,2.34,0.12)):
    c=trk[str(k)]; img=cv2.imread('/home/user/work/fr/f_%03d.png'%k)
    R=np.array(c['R']); C=-R.T@np.array(c['t']); sd=1 if C[0]>0 else -1
    pts=np.array([[0,2.41,0.36],[0,2.27,0.31],[sd*0.2,2.37,0.07],[0,2.06,0.05],[sd*0.17,2.45,0.2],[-sd*0.12,2.40,0.25]])
    u,v,z=bake.project(c,pts)
    m=25; x0=int(u.min())-m; x1=int(u.max())+m; y0=int(v.min())-m; y1=int(v.max())+m
    w=max(x1-x0,y1-y0); x0=(x0+x1)//2-w//2; y0=(y0+y1)//2-w//2; x0-=x0%10; y0-=y0%10
    crop=img[y0:y0+w,x0:x0+w]
    sc=sc or max(2,int(780/w))
    g=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY); cl=cv2.createCLAHE(3.0,(4,4)).apply(g); cl=cv2.cvtColor(cl,cv2.COLOR_GRAY2BGR)
    outs=[]
    for im in (crop,cl):
        z_=cv2.resize(im,(w*sc,w*sc),interpolation=cv2.INTER_CUBIC)
        for gg in range(0,w+1,10):
            col=(0,0,255) if (x0+gg)%50==0 else (110,110,110)
            cv2.line(z_,(gg*sc,0),(gg*sc,w*sc),col,1)
            if (x0+gg)%50==0: cv2.putText(z_,str(x0+gg),(gg*sc+2,12),0,0.4,(0,255,255),1)
            col=(0,0,255) if (y0+gg)%50==0 else (110,110,110)
            cv2.line(z_,(0,gg*sc),(w*sc,gg*sc),col,1)
            if (y0+gg)%50==0: cv2.putText(z_,str(y0+gg),(2,gg*sc-3),0,0.4,(0,255,255),1)
        outs.append(z_)
    o=np.concatenate(outs,1); cv2.putText(o,'frame %d'%k,(10,w*sc-10),0,0.8,(255,255,0),2)
    cv2.imwrite(out or '/home/user/work/tr26/v_%03d.jpg'%k,o,[cv2.IMWRITE_JPEG_QUALITY,92])
    return x0,y0,w,sc
if __name__=='__main__':
    for k in sys.argv[1:]: print(k, view(int(k)))
