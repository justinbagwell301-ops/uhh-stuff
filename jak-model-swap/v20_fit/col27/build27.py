"""v27 = v26 (new mouth, rebaked skin) + video-matched smooth hair + darker head strap and sideburns
(own materials, so the body straps keep their colours) + preview stand-in eye showing the new iris."""
import numpy as np, sys, cv2, json
sys.path.insert(0,'/home/user/work/py'); sys.path.insert(0,'/home/user/work/col27')
import glbfull, hairtex
def split_head(M, mat, newmat, mul, blur=0.0):
    p=[q for q in M['prims'] if q['mat']==mat][0]; X=p['attrs']['POSITION']; I=np.asarray(p['I']).reshape(-1,3)
    head=(X[I][:,:,1].min(1)>2.385)
    if not head.any(): return 0
    def sub(tri):
        used=np.unique(tri); rm=-np.ones(len(X),np.int64); rm[used]=np.arange(len(used))
        return {k:np.asarray(v)[used] for k,v in p['attrs'].items()}, rm[tri].astype(np.uint32)
    a1,i1=sub(I[~head]); a2,i2=sub(I[head])
    p['attrs']=a1; p['I']=i1
    img=cv2.imdecode(np.frombuffer(M['mats'][mat]['image'],np.uint8),cv2.IMREAD_COLOR).astype(np.float32)
    img=np.clip(img*np.array(mul[::-1],np.float32),0,255)
    if blur>0: img=cv2.GaussianBlur(img,(0,0),blur)
    mj=json.loads(json.dumps(M['mats'][mat]['json']))
    M['mats'][newmat]={'json':mj,'image':cv2.imencode('.png',img.astype(np.uint8))[1].tobytes(),'image_name':newmat,'mime':'image/png','sampler':M['mats'][mat]['sampler']}
    idx=[i for i,q in enumerate(M['prims']) if q is p][0]
    M['prims'].insert(idx+1,{'attrs':a2,'I':i2,'mat':newmat})
    return int(head.sum())
def run(src,dst,gen):
    coefs=np.load('/home/user/work/col27/hair_coefs.npy')
    hairtex.run(src,'/tmp/b27.glb',coefs,tag='v27')
    M=glbfull.load('/tmp/b27.glb')
    n1=split_head(M,'Material__64','StrapHead',(0.72,0.74,0.66))
    n2=split_head(M,'Material__72','Sideburns',(0.70,0.64,0.60),blur=1.5)
    glbfull.save(M,dst,generator=gen)
    print(dst,'strap tris',n1,'sideburn tris',n2)
if __name__=='__main__':
    run(sys.argv[1],sys.argv[2],sys.argv[3])
