import cv2, numpy as np, sys
def gz(path, x0, y0, w, h, scale, out, step=10):
    img=cv2.imread(path)[y0:y0+h,x0:x0+w]; z=cv2.resize(img,(w*scale,h*scale),interpolation=cv2.INTER_CUBIC)
    for g in range(0,w+1,step):
        c=(0,0,255) if (x0+g)%50==0 else (90,90,90); cv2.line(z,(g*scale,0),(g*scale,h*scale),c,1)
        if (x0+g)%50==0: cv2.putText(z,str(x0+g),(g*scale+2,12),cv2.FONT_HERSHEY_SIMPLEX,0.4,(0,255,255),1)
    for g in range(0,h+1,step):
        c=(0,0,255) if (y0+g)%50==0 else (90,90,90); cv2.line(z,(0,g*scale),(w*scale,g*scale),c,1)
        if (y0+g)%50==0: cv2.putText(z,str(y0+g),(2,g*scale-2),cv2.FONT_HERSHEY_SIMPLEX,0.4,(0,255,255),1)
    cv2.imwrite(out,z)
if __name__=='__main__':
    a=sys.argv; gz(a[1],int(a[2]),int(a[3]),int(a[4]),int(a[5]),int(a[6]),a[7])
