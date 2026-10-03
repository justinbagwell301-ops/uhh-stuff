import numpy as np, json, sys, os
sys.path.insert(0,'/root/w2/trk')
import tk
anch={int(k):np.array(v) for k,v in json.load(open('/root/w2/trk/anchors.json')).items()}
frames=sorted(int(f[2:6]) for f in os.listdir('/root/w2/vf'))
for a in [int(x) for x in sys.argv[1:]]:
    res={}; ia=frames.index(a)
    for direction in (1,-1):
        p=anch[a].copy(); prev=p.copy(); bad=0
        for i in (range(ia,len(frames)) if direction==1 else range(ia,-1,-1)):
            v=frames[i]; p2,c=tk.fit(v,p+0.5*(p-prev),prior=p,lam=0.02,taus=(6,4,3)); q=tk.quality(v,p2)
            res[v]=dict(p=p2.tolist(),cost=c,**q); prev,p=p,p2
            bad=bad+1 if q['near']<0.35 else 0
            if bad>=6: break
    json.dump(res,open(f'/root/w2/trk/track_{a}.json','w')); print('done',a,len(res),flush=True)
