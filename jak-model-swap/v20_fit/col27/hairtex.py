"""New smooth hair texture: colour field fitted to the video (golden tips, yellow body, green roots)."""
import numpy as np, sys, cv2, subprocess, json
sys.path.insert(0,'/home/user/work/py'); sys.path.insert(0,'/home/user/work/col27')
import glb, glbfull, atlas
def weld(X):
    key=np.round(X/1e-5).astype(np.int64); _,first,inv=np.unique(key,axis=0,return_index=True,return_inverse=True); return first,inv.ravel()
def feats(X):
    x,y,z=np.abs(X[:,0]),X[:,1],X[:,2]
    cols=[np.ones(len(X)),y,z,x,y*y,z*z,x*x,y*z,y*x,z*x,y**3,z**3,y*y*z,y*z*z]
    return np.stack(cols,1)
def fit_field(obs):
    X=obs['X']; vm=obs['vm']; vw=obs['vw']; s=vw>0.8
    hsv=cv2.cvtColor(np.clip(vm,0,255).astype(np.uint8).reshape(-1,1,3),cv2.COLOR_RGB2HSV).reshape(-1,3).astype(float)
    A=feats(X[s]); w=np.sqrt(np.minimum(vw[s],5))
    # hue as a unit vector (avoids wrap issues; hair hues 15-70 anyway)
    coefs=[]
    for ch in range(3):
        c,*_=np.linalg.lstsq(A*w[:,None],hsv[s,ch]*w,rcond=None); coefs.append(c)
    return np.array(coefs)
def field(coefs,X,vgain=1.3,vmax=232,smin=150):
    h=feats(X)@coefs.T
    H=np.clip(h[:,0],17,70); S=np.clip(np.maximum(h[:,1],smin),0,235); V=np.clip(h[:,2]*vgain,70,vmax)
    g=np.clip((H-35)/25,0,1); V=V*(1-0.28*g); S=S*(1-0.08*g)          # roots: darker olive green like the video
    rgb=cv2.cvtColor(np.stack([H,S,V],1).astype(np.uint8).reshape(-1,1,3),cv2.COLOR_HSV2RGB).reshape(-1,3)
    return rgb
STRAND=0.45
def run(src,dst,coefs,N=1024,tag='h'):
    M=glbfull.load(src)
    for mat in ['Material__0','Material__1']:
        p=[q for q in M['prims'] if q['mat']==mat][0]
        X=p['attrs']['POSITION'].astype(float); I=p['I'].reshape(-1,3).astype(np.int64)
        first,inv=weld(X); Vw=X[first]; Fw=inv[I]
        np.savez('/tmp/hp_%s.npz'%mat,V=Vw,F=Fw)
        subprocess.run(['python3','/home/user/work/col27/bl_unwrap_prim.py','/tmp/hp_%s.npz'%mat,'/tmp/hp_%s_uv.npy'%mat,'66'],capture_output=True)
        UV=np.load('/tmp/hp_%s_uv.npy'%mat)
        ys,xs,t,Bc,inside=atlas.rasterize(UV,N)
        P3=(np.clip(Bc,0,None)/np.clip(Bc,0,None).sum(1,keepdims=True))[:,:,None]*Vw[Fw[t]]
        P3=P3.sum(1)
        rgb=field(coefs,P3).astype(np.float32)
        # soft strand shading from the original hair texture (low contrast)
        oldimg=cv2.cvtColor(cv2.imdecode(np.frombuffer(M['mats'][mat]['image'],np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2GRAY).astype(np.float32)
        ouv=p['attrs']['TEXCOORD_0'].astype(np.float64)[I]                    # (nt,3,2) original uv per corner
        Bn=np.clip(Bc,0,None); Bn/=Bn.sum(1,keepdims=True)
        tuv=(Bn[:,:,None]*ouv[t]).sum(1)
        oh,ow=oldimg.shape; L=oldimg[np.clip(((tuv[:,1]%1)*oh).astype(int),0,oh-1),np.clip(((tuv[:,0]%1)*ow).astype(int),0,ow-1)]
        Lb=cv2.GaussianBlur(oldimg,(0,0),max(oh,ow)/40.0)[np.clip(((tuv[:,1]%1)*oh).astype(int),0,oh-1),np.clip(((tuv[:,0]%1)*ow).astype(int),0,ow-1)]
        det=np.clip(L/np.maximum(Lb,1),0.75,1.25); det=1+(det-1)*STRAND
        rgb=np.clip(rgb*det[:,None],0,255)
        img=np.zeros((N,N,3),np.float32); mask=np.zeros((N,N),bool); img[ys,xs]=rgb; mask[ys,xs]=True
        from scipy.ndimage import distance_transform_edt, gaussian_filter
        d,ind=distance_transform_edt(~mask,return_indices=True); img=img[ind[0],ind[1]]
        # subtle soft strand shading from the old texture (low contrast, blurred)
        img=np.clip(cv2.GaussianBlur(img,(0,0),0.7),0,255).astype(np.uint8)
        # new per-corner UVs -> split vertices
        co=I.reshape(-1); uv=UV.reshape(-1,2)
        key=np.c_[co,np.round(uv*1e6).astype(np.int64)]; _,fi,iv=np.unique(key,axis=0,return_index=True,return_inverse=True); iv=iv.ravel()
        at={k:np.asarray(v)[co[fi]] for k,v in p['attrs'].items() if k!='TEXCOORD_0'}
        tuv=uv[fi].copy(); tuv[:,1]=1-tuv[:,1]; at['TEXCOORD_0']=tuv.astype(np.float32)
        p['attrs']=at; p['I']=iv.reshape(-1,3).astype(np.uint32)
        M['mats'][mat]['image']=cv2.imencode('.png',cv2.cvtColor(img,cv2.COLOR_RGB2BGR))[1].tobytes()
        cv2.imwrite('/home/user/work/col27/hair_%s_%s.png'%(tag,mat),cv2.cvtColor(img,cv2.COLOR_RGB2BGR))
    glbfull.save(M,dst,generator=M['asset'].get('generator'))
if __name__=='__main__':
    obs=np.load('/home/user/work/col27/hair_obs.npz'); coefs=fit_field(obs); np.save('/home/user/work/col27/hair_coefs.npy',coefs)
    X=obs['X']; rgb=field(coefs,X)
    for y0 in np.arange(2.45,3.35,0.1):
        m=(X[:,1]>=y0)&(X[:,1]<y0+0.1)
        if m.any(): print('y %.2f field RGB %s'%(y0,rgb[m].mean(0).round(0)))
    run(sys.argv[1],sys.argv[2],coefs)
