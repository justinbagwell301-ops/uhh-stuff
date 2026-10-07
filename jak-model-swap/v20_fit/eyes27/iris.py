"""Replacement for Jak's in-game iris texture (tpage eichar, bam-iris-16x16).
The game composites each eye cell as: clear to this texture's (0,0) colour, iris sprite (this texture,
whole cell at iris-scale 1), pupil sprite, eyelid sprite; the iris position/blink come from Jak's animations.
Sizes are measured from the PS3 launcher video in eye-texture space: iris ellipse rx 0.26, ry 0.34 of the cell
(the game's own iris is about 0.23 x 0.275)."""
import numpy as np, cv2
SCLERA=(228,233,243)
def iris_texture(N=128, rx=0.26, ry=0.34):
    yy,xx=(np.mgrid[0:N,0:N]+0.5)/N; dx=(xx-0.5)/rx; dy=(yy-0.5)/ry      # rows go down the eye
    d=np.hypot(dx,dy); ang=np.arctan2(dy,dx)                              # ang>0: lower half
    img=np.zeros((N,N,3),np.float32); img[:]=SCLERA
    t=np.clip(d,0,1)[...,None]
    iris=np.array([5,7,18],np.float32)*(1-t**1.5)+np.array([14,26,62],np.float32)*(t**1.5)
    # light-blue crescent in the lower part of the iris (seen in every front frame of the video)
    arc=np.exp(-((d-0.68)/0.075)**2)*np.clip(np.sin(ang),0,1)**3
    iris=iris*(1-0.8*arc[...,None])+np.array([110,170,228],np.float32)*0.8*arc[...,None]
    # faint upper-left gloss
    gl=np.exp(-((dx+0.35)**2+(dy+0.45)**2)/0.03); iris=iris+np.array([60,70,90],np.float32)*0.35*gl[...,None]
    edge=np.exp(-((d-0.97)/0.05)**2); iris*=(1-0.45*edge)[...,None]           # dark rim
    a=np.clip((1.0-d)*N*min(rx,ry)/1.2+0.5,0,1)[...,None]                  # antialiased edge
    img=img*(1-a)+iris*a
    out=np.clip(img,0,255).astype(np.uint8); out[0,0]=SCLERA
    return out
def pupil_disc(img, r=0.137, col=(4,5,10)):
    N=img.shape[0]; yy,xx=(np.mgrid[0:N,0:N]+0.5)/N; d=np.hypot(xx-0.5,yy-0.5)
    a=np.clip((r-d)*N/1.2+0.5,0,1)[...,None]; return (img*(1-a)+np.array(col)*a).astype(np.uint8)
if __name__=='__main__':
    import sys
    t=iris_texture(); cv2.imwrite(sys.argv[1],cv2.cvtColor(np.dstack([t,np.full(t.shape[:2],255,np.uint8)]),cv2.COLOR_RGBA2BGRA))
    if len(sys.argv)>2: cv2.imwrite(sys.argv[2],cv2.cvtColor(pupil_disc(t),cv2.COLOR_RGB2BGR))
