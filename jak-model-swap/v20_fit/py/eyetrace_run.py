import sys; sys.path.insert(0,'/home/user/work/py')
import numpy as np, json, cv2, eyetrace, pickle
trk=json.load(open('trk/track_final.json'))
res={-1:[],1:[]}; qa=[]
for k in sorted(trk,key=int):
    ki=int(k)
    if 101<=ki<=107: continue
    cam=trk[k]; R=np.array(cam['R']); fwd=R[2]
    if -fwd[2]<0.8: continue
    img=cv2.imread('fr/f_%03d.png'%ki)
    for side in (-1,1):
        s=eyetrace.segment(img,cam,side)
        if s is None: continue
        c,reg,box=s
        X,miss=eyetrace.backproject(cam,c,side)
        res[side].append((ki,X,miss.mean(),c)); qa.append((ki,side,c,box))
pickle.dump(res,open('bake/eyetrace.pkl','wb'))
for side in (-1,1):
    allr=[]; c0=np.array([0.108*side,2.487]); th=np.linspace(-np.pi,np.pi,72,endpoint=False)
    for ki,X,mf,c in res[side]:
        d=X[:,:2]-c0; a=np.arctan2(d[:,1],d[:,0]); r=np.hypot(d[:,0],d[:,1]); o=np.argsort(a)
        allr.append(np.interp(th,a[o],r[o],period=2*np.pi))
    allr=np.array(allr); med=np.median(allr,0); mad=np.median(np.abs(allr-med),0)
    print('side',side,'n',len(allr)); print(' r med',(med*1000).round(0)[::6]); print(' mad',(mad*1000).round(1)[::6])
    np.save('bake/eyer_%d.npy'%side,np.c_[th,med]); np.save('bake/eyer_all_%d.npy'%side,allr)
S='/tmp/claude-0/-home-user-uhh-stuff/9a1f4ee4-5858-5447-885b-689b5c595735/scratchpad/'
tiles=[]
for ki,side,c,box in qa[::4][:24]:
    img=cv2.imread('fr/f_%03d.png'%ki); x0,y0,x1,y1=box
    cv2.polylines(img,[c.astype(np.int32)],True,(255,0,255),1)
    tiles.append(cv2.resize(img[y0:y1,x0:x1],(200,200)))
while len(tiles)%6: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(S+'eyetrace_qa.jpg',np.concatenate([np.concatenate(tiles[i:i+6],1) for i in range(0,len(tiles),6)],0))
