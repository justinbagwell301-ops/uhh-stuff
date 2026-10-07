"""recompute smooth (welded per group) vertex normals; vn index == v index in this OBJ"""
import numpy as np, sys
src,dst=sys.argv[1:3]
lines=open(src).read().split('\n')
V=np.array([[float(x) for x in l.split()[1:4]] for l in lines if l.startswith('v ')])
N=np.zeros_like(V); cur=None; gf={}
for l in lines:
    if l.startswith('g '): cur=l[2:].strip()
    elif l.startswith('f '): gf.setdefault(cur,[]).append([int(t.split('/')[0])-1 for t in l.split()[1:]])
for g,faces in gf.items():
    T=np.array([(f[0],f[k],f[k+1]) for f in faces for k in range(1,len(f)-1)])
    ids=np.unique(T); key=np.round(V[ids]/1e-4).astype(np.int64); _,inv=np.unique(key,axis=0,return_inverse=True)
    node=np.full(len(V),-1); node[ids]=inv.ravel()
    acc=np.zeros((inv.max()+1,3)); P=V
    fn=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]); fu=fn/(np.linalg.norm(fn,axis=1,keepdims=True)+1e-12)
    for k in range(3):
        e1=P[T[:,(k+1)%3]]-P[T[:,k]]; e2=P[T[:,(k+2)%3]]-P[T[:,k]]
        ang=np.arccos(np.clip((e1*e2).sum(1)/(np.linalg.norm(e1,axis=1)*np.linalg.norm(e2,axis=1)+1e-12),-1,1))
        np.add.at(acc,node[T[:,k]],fu*ang[:,None])
    n=acc[node[ids]]; N[ids]=n/(np.linalg.norm(n,axis=1,keepdims=True)+1e-12)
k=0
for i,l in enumerate(lines):
    if l.startswith('vn '): lines[i]='vn %.5f %.5f %.5f'%tuple(N[k]); k+=1
assert k==len(V)
open(dst,'w').write('\n'.join(lines)); print('normals',k)
