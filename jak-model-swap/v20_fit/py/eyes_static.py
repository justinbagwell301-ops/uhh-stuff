"""Static-eye variant: own eyeball (game eye mesh moved to the PS3 eye position, enlarged) with a painted PS3-style eye."""
import numpy as np, json, sys, cv2
sys.path.insert(0,'/home/user/work/py'); sys.path.insert(0,'/home/user/uhh-stuff/jak-model-swap/tools')
import eyecheck, eyepush, animeyes25, glbfull
E=json.load(open('/home/user/uhh-stuff/jak-model-swap/tools/rip_eyes.json'))
CX=0.098; IRIS_Y=2.4855; K=1.25; GAME_CX=0.1239; LOOK_Y=2.499
ZF=0.0; BULGE=0.0; BR=0.075
def xf(P, s):
    P=np.array(P,float).copy(); P[:,0]+=s*(CX-GAME_CX)
    c=np.array([s*CX,IRIS_Y]); P[:,:2]=c+(P[:,:2]-c)*K
    r=np.hypot(*(P[:,:2]-c).T); P[:,2]+=ZF+BULGE*np.clip(1-(r/BR)**2,0,1); return P
def eyemesh(s):
    e=E['rip_jak.glb:programmer_eye_left' if s>0 else 'rip_jak.glb:programmer_eye_right']
    return xf(e['P'],s), np.array(e['UV'],float), np.array(e['I']).reshape(-1,3)
def eyeT_static(s):
    P,UV,I=eyemesh(s); return P[I]
def patch():
    eyecheck.eyeT=eyeT_static; eyepush.eyeT=eyeT_static; animeyes25.eyeT=eyeT_static; animeyes25.OPEN_CX=CX
def eye_texture(s, n=256, iris_r=0.0325, pupil_r=0.018):
    P,UV,I=eyemesh(s); img=np.zeros((n,n,3),np.float32); cnt=np.zeros((n,n))
    ys,xs=np.mgrid[0:n,0:n]; q=np.c_[(xs.ravel()+0.5)/n,(ys.ravel()+0.5)/n]
    X=np.full((len(q),3),np.nan)
    for t in I:
        a,b,c=UV[t]; M=np.array([[b[0]-a[0],c[0]-a[0]],[b[1]-a[1],c[1]-a[1]]])
        if abs(np.linalg.det(M))<1e-12: continue
        l=np.linalg.solve(M,(q-a).T).T; w0=1-l.sum(1); ok=(l[:,0]>=-0.02)&(l[:,1]>=-0.02)&(w0>=-0.02)
        X[ok]=(w0[ok,None]*P[t[0]]+l[ok,0:1]*P[t[1]]+l[ok,1:2]*P[t[2]])
    # fill texels outside the mesh by nearest
    bad=np.isnan(X[:,0])
    if bad.any():
        from scipy.spatial import cKDTree
        kd=cKDTree(q[~bad]); _,j=kd.query(q[bad]); X[bad]=X[~bad][j]
    c=np.array([s*CX,LOOK_Y]); d=X[:,:2]-c; d[:,1]/=1.3; r=np.hypot(*d.T)
    # sclera: light grey-blue, darker toward the rim
    rim=np.clip((r-0.03)/0.04,0,1)
    col=np.array([232,236,242],np.float32)[None]*(1-0.25*rim[:,None])+np.array([150,165,190],np.float32)[None]*0.25*rim[:,None]
    # iris: dark navy with a lighter blue crescent at the bottom (as in the video)
    iris=r<iris_r
    lower=np.clip(-d[:,1]/iris_r,0,1)*np.clip((r/iris_r-0.45)/0.4,0,1)
    icol=np.array([18,28,62],np.float32)[None]*(1-lower[:,None])+np.array([70,120,185],np.float32)[None]*lower[:,None]
    edge=np.clip((iris_r-r)/0.0015,0,1)
    col=col*(1-(edge*iris)[:,None])+icol*(edge*iris)[:,None]
    pup=np.clip((pupil_r-r)/0.0012,0,1); col=col*(1-pup[:,None])+np.array([5,6,12],np.float32)[None]*pup[:,None]
    # highlight up and toward the outer side
    h=np.hypot(d[:,0]-s*0.009,d[:,1]-0.013); hl=np.clip((0.0065-h)/0.0012,0,1)
    col=col*(1-hl[:,None])+255*hl[:,None]
    img=col.reshape(n,n,3)
    return cv2.cvtColor(np.clip(img,0,255).astype(np.uint8),cv2.COLOR_RGB2BGR)
def add_eyeballs(path, out, gen):
    M=glbfull.load(path)
    Ps=[];UVs=[];Is=[];o=0
    for s in (1,-1):
        P,UV,I=eyemesh(s); Ps.append(P); UVs.append(UV); Is.append(I+o); o+=len(P)
    P=np.vstack(Ps); UV=np.vstack(UVs); I=np.vstack(Is)
    tex=np.concatenate([eye_texture(1),eye_texture(-1)],1)   # left half: +x eye, right half: -x eye
    n=len(Ps[0]); UV2=UV.copy(); UV2[:n,0]=UV[:n,0]*0.5; UV2[n:,0]=0.5+UV[n:,0]*0.5
    J=np.zeros((len(P),4),np.uint8); J[:,0]=6; W=np.zeros((len(P),4),np.float32); W[:,0]=1
    N=np.tile([0,0,1.0],(len(P),1)).astype(np.float32)
    M['prims'].append({'attrs':{'POSITION':P.astype(np.float32),'NORMAL':N,'TEXCOORD_0':UV2.astype(np.float32),'JOINTS_0':J,'WEIGHTS_0':W},'I':I.astype(np.uint32),'mat':'EyeStatic'})
    mj=json.loads(json.dumps(M['mats']['EyeMask']['json']))
    M['mats']['EyeStatic']={'json':mj,'image':cv2.imencode('.png',tex)[1].tobytes(),'image_name':'EyeStatic','mime':'image/png','sampler':M['mats']['EyeMask']['sampler']}
    M['node']=json.loads(json.dumps(M['node'])); M['node'].setdefault('extras',{})['copy_eye_draws']=0
    glbfull.save(M,out,generator=gen)
    cv2.imwrite('/home/user/work/bake/eyestatic_tex.png',tex)
if __name__=='__main__':
    patch()
    src,dst,band=sys.argv[1],sys.argv[2],float(sys.argv[3])
    if len(sys.argv)>5: ZF=float(sys.argv[4]); BULGE=float(sys.argv[5])
    animeyes25.build(src,'/tmp/es_tmp.glb',0.0,None,band=band,gen='JDJak v25 static PS3 eyes')
    add_eyeballs('/tmp/es_tmp.glb',dst,'JDJak v25 (static eyes placed as in the video)')
