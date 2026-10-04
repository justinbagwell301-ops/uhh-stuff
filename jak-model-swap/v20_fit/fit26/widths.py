import numpy as np, json, sys, cv2, subprocess
sys.path.insert(0,'/home/user/work/py'); sys.path.insert(0,'/home/user/work/fit26')
import glb, glbfull, viz
from headmesh import Head
TRK=json.load(open('/home/user/work/fit26/track26.json')); TR=json.load(open('/home/user/work/fit26/traces.json'))
def measure(V, tag):
    viz.head_glb(V,'/tmp/w_%s.glb'%tag)
    M=glbfull.load('/tmp/w_%s.glb'%tag); M['prims']=[p for p in M['prims'] if p['mat']=='Material__79']; M['mats']={'Material__79':M['mats']['Material__79']}; glbfull.save(M,'/tmp/w_%s.glb'%tag)
    cams={'p'+k:{kk:TRK[k][kk] for kk in ['R','t','f','W','H']} for k in ['46','109']}
    json.dump(cams,open('/tmp/wcams.json','w'))
    subprocess.run(['python3','/home/user/work/py/brender.py','/tmp/w_%s.glb'%tag,'/tmp/wcams.json','/tmp/w_%s'%tag,'1','flat'],capture_output=True)
    out={}
    for k in ['46','109']:
        a=cv2.imread('/tmp/w_%s/p%s.png'%(tag,k),cv2.IMREAD_UNCHANGED)[:,:,3]>0
        for si,s in enumerate(TR[k]):
            for x,y in s['pts']:
                xs=np.nonzero(a[y])[0]; cand=xs[(xs>x-80)&(xs<x+80)]
                if not len(cand): continue
                mx=cand.min() if si==0 else cand.max(); d=(mx-x) if si==0 else (x-mx)
                out.setdefault(y if k=='46' else y,[]).append(d)
        print(tag,k,[(y,(lambda xs_:(xs_.min() if si==0 else xs_.max()))(np.nonzero(a[y])[0]) - x) for si,s in enumerate(TR[k]) for x,y in s['pts'][:0]])
    return out
