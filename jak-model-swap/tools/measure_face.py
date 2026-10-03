"""Measured face half-width by height (skin of the head, z>-0.05, |x|<0.40) next to face_u's target. Usage: measure_face.py model.glb"""
import sys,numpy as np
from gl import load
import face_u
g,pr,_=load(sys.argv[1]); names=[m.name for m in g.materials]; H=pr[names.index('Material__79')]
head=(H['P'][H['I']][:,:,1]>1.9).all(1); P=H['P'][np.unique(H['I'][head])].astype(float)
print(' y     measured  target')
for y0 in np.arange(2.12,2.46,0.02):
    s=P[(P[:,1]>=y0)&(P[:,1]<y0+0.02)&(P[:,2]>-0.05)&(np.abs(P[:,0])<0.40)]
    if len(s): print('%.2f   %.3f    %.3f'%(y0+0.01,np.abs(s[:,0]).max(),np.interp(y0+0.01,face_u.TGT_Y,face_u.TGT_W)))
