import cv2, numpy as np, json, sys
sys.path.insert(0,'/home/user/work/py'); import bake
trk=json.load(open('/home/user/work/fit26/track26.json'))
def view(k, out):
    c=trk[str(k)]; img=cv2.imread('/home/user/work/fr/f_%03d.png'%k)
    u,v,z=bake.project(c,np.array([[0.08,2.32,0.15]])); hp=int(c['f']*0.2/z[0])
    x0=int(u[0])-hp; y0=int(v[0])-hp; x0-=x0%10; y0-=y0%10; w=2*hp; sc=max(2,800//w)
    crop=img[y0:y0+w,x0:x0+w]
    lab=cv2.cvtColor(crop,cv2.COLOR_BGR2LAB); L=lab[:,:,0]
    L2=cv2.createCLAHE(4.0,(3,3)).apply(L); g=cv2.GaussianBlur(L.astype(float),(0,0),1.5)
    gx=cv2.Sobel(g,cv2.CV_64F,1,0); gy=cv2.Sobel(g,cv2.CV_64F,0,1); gm=np.hypot(gx,gy); gm=np.clip(gm/np.percentile(gm,98)*255,0,255).astype(np.uint8)
    outs=[]
    for im in (crop,cv2.cvtColor(L2,cv2.COLOR_GRAY2BGR),cv2.cvtColor(gm,cv2.COLOR_GRAY2BGR)):
        z_=cv2.resize(im,(w*sc,w*sc),interpolation=cv2.INTER_CUBIC)
        for gg in range(0,w+1,10):
            col=(0,0,255) if (x0+gg)%50==0 else (90,90,90); cv2.line(z_,(gg*sc,0),(gg*sc,w*sc),col,1)
            if (x0+gg)%50==0: cv2.putText(z_,str(x0+gg),(gg*sc+2,12),0,0.4,(0,255,255),1)
            col=(0,0,255) if (y0+gg)%50==0 else (90,90,90); cv2.line(z_,(0,gg*sc),(w*sc,gg*sc),col,1)
            if (y0+gg)%50==0: cv2.putText(z_,str(y0+gg),(2,gg*sc-3),0,0.4,(0,255,255),1)
        outs.append(z_)
    cv2.imwrite(out,np.concatenate(outs[:2],1)); cv2.imwrite(out.replace('.jpg','_g.jpg'),outs[2])
    return x0,y0,w,sc
if __name__=='__main__':
    for k in sys.argv[1:]: print(k,view(int(k),'/home/user/work/tr26/j_%03d.jpg'%int(k)))
