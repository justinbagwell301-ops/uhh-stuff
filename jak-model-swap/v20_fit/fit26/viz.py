import numpy as np, json, sys, cv2, subprocess, os
sys.path.insert(0,'/home/user/work/py')
import glb, glbfull
from headmesh import Head
TRK=json.load(open('/home/user/work/fit26/track26.json')); TR=json.load(open('/home/user/work/fit26/traces.json'))
def head_glb(Vnew, out, src='/home/user/work/v23.glb'):
    J,B,P=glb.prims(src); h=Head(P)
    M=glbfull.load(src)
    hp=[p for p in M['prims'] if p['mat']=='Material__79'][0]
    X=hp['attrs']['POSITION'].astype(float); X=Vnew[h.inv]
    hp['attrs']['POSITION']=X.astype(np.float32)
    # normals from welded
    F=h.F; fn=np.cross(Vnew[F[:,1]]-Vnew[F[:,0]],Vnew[F[:,2]]-Vnew[F[:,0]]); vn=np.zeros_like(Vnew)
    for k in range(3): np.add.at(vn,F[:,k],fn)
    vn/=np.linalg.norm(vn,axis=1,keepdims=True)+1e-12; hp['attrs']['NORMAL']=vn[h.inv].astype(np.float32)
    keep={'Material__79','Material__77'}
    M['prims']=[p for p in M['prims'] if p['mat'] in keep]
    for k in list(M['mats']):
        if k not in keep: M['mats'].pop(k)
    glbfull.save(M,out)
def sheet(Vs, labels, frames, out, size=330):
    cams={}
    for k in frames: c=TRK[k]; cams['p'+k]={kk:c[kk] for kk in ['R','t','f','W','H']}
    json.dump(cams,open('/tmp/vizcams.json','w'))
    rows=[]
    imgs={}
    for i,V in enumerate(Vs):
        head_glb(V,'/tmp/viz_%d.glb'%i)
        subprocess.run(['python3','/home/user/work/py/brender.py','/tmp/viz_%d.glb'%i,'/tmp/vizcams.json','/tmp/viz_%d'%i,'1','clay'],capture_output=True)
    import bake
    for k in frames:
        c=TRK[k]; f=cv2.imread('/home/user/work/fr/f_%03d.png'%int(k))
        u,v,z=bake.project(c,np.array([[0.04,2.33,0.15]])); hp=int(c['f']*0.24/z[0]); x0,y0=int(u[0])-hp,int(v[0])-hp
        tiles=[]
        fv=f.copy()
        for seg in TR.get(k,[]): cv2.polylines(fv,[np.array(seg['pts'],np.int32)],False,(0,255,0),2)
        tiles.append(cv2.resize(fv[y0:y0+2*hp,x0:x0+2*hp],(size,size)))
        for i in range(len(Vs)):
            r=cv2.imread('/tmp/viz_%d/p%s.png'%(i,k),cv2.IMREAD_UNCHANGED); a=r[:,:,3:]/255.
            cl=(r[:,:,:3]*a+40*(1-a)).astype(np.uint8)
            sil=cv2.Canny((r[:,:,3]>0).astype(np.uint8)*255,50,150)
            ov=(f*0.6+cl*0.4).astype(np.uint8)*0; ov=cl.copy()
            for seg in TR.get(k,[]): cv2.polylines(ov,[np.array(seg['pts'],np.int32)],False,(0,255,0),2)
            t=cv2.resize(ov[y0:y0+2*hp,x0:x0+2*hp],(size,size)); cv2.putText(t,labels[i],(5,18),0,0.5,(0,255,255),1); tiles.append(t)
        rows.append(np.concatenate(tiles,1))
    cv2.imwrite(out,np.concatenate(rows,0),[cv2.IMWRITE_JPEG_QUALITY,88])
