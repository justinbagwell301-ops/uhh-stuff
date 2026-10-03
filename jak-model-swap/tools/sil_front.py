"""Front silhouette half-width of Jak's head skin by height (rasterised), next to face_egg's target. Usage: sil_front.py model.glb [y_from y_to]"""
import sys,numpy as np
from gl import load; from rast import *
import face_egg
def silhouette(path,ys):
    g,pr,_=load(path); names=[m.name for m in g.materials]; tx=textures(g)
    sk=[d for d in pr if names[d['mat']]=='Material__79']
    for d in sk:
        d.setdefault('N',np.tile([0,0,1.0],(len(d['P']),1))); d['Q']=d['P']; d['NQ']=d['N']; I=d['I']; d['I']=I[(d['P'][I][:,:,1]>2.05).any(1)]
    im,(lo,hi,sc)=render(sk,tx,'front',(-0.30,2.0),(0.30,2.6),900,'Q',bg=(255,0,255))
    m=(np.abs(np.asarray(im).astype(int)-np.array([255,0,255])).sum(2)>30); out=[]
    for y in ys:
        row=int((hi[1]-y)*sc); c=int((0-lo[0])*sc); L=c; Rr=c
        while L>0 and m[row,L-1]: L-=1
        while Rr<m.shape[1]-1 and m[row,Rr+1]: Rr+=1
        out.append(((Rr-L)/2)/sc)
    return np.array(out)
if __name__=='__main__':
    ys=np.arange(2.42,2.16,-0.02); cols=[silhouette(f,ys) for f in sys.argv[1:]]
    print(' y     '+'  '.join(f.split('/')[-1][:10].ljust(10) for f in sys.argv[1:])+'  target')
    for i,y in enumerate(ys): print('%.2f  '%y+'  '.join('%.3f     '%c[i] for c in cols)+'  %.3f'%float(face_egg.target_width(np.array([y]))[0]))
