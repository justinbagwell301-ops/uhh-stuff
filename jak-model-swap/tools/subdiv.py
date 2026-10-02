"""One level of Loop subdivision for Jak's head skin (Headlegs triangles above the waist).
Positions are smoothed on the welded mesh; UVs and skin weights are interpolated per triangle so texture seams stay put."""
import json,struct,sys,numpy as np
from collections import defaultdict
from gl import load
from writer import write
def loop_subdivide(P,UV,J,W,I,fix_boundary=False,N=None):
    key=np.round(P/1e-6).astype(np.int64); _,wid,inv=np.unique(key,axis=0,return_index=True,return_inverse=True); inv=inv.ravel()
    Q=P[wid].astype(float); nW=len(Q); F=inv[I]
    # welded edges -> faces
    ef=defaultdict(list)
    for fi,(a,b,c) in enumerate(F):
        for u,v,o in ((a,b,c),(b,c,a),(c,a,b)): ef[(min(u,v),max(u,v))].append(o)
    nb=defaultdict(set); bnb=defaultdict(set); bad=set()
    for (u,v),os in ef.items():
        nb[u].add(v); nb[v].add(u)
        if len(os)==1: bnb[u].add(v); bnb[v].add(u)
        if len(os)>2 or u==v: bad.update((u,v))
    # new positions of original (welded) vertices
    Qn=Q.copy()
    for v in range(nW):
        if v in bad or not nb[v]: continue
        if bnb[v]:
            if fix_boundary: continue          # open edges (material borders) stay exactly where they are, so neighbouring pieces never crack apart
            if len(bnb[v])==2: a,b=list(bnb[v]); Qn[v]=0.75*Q[v]+0.125*(Q[a]+Q[b])
            continue
        n=len(nb[v]); beta=3/(8*n) if n>3 else 3/16
        Qn[v]=(1-n*beta)*Q[v]+beta*Q[list(nb[v])].sum(0)
    # edge points
    epos={}
    for (u,v),os in ef.items():
        if len(os)==2 and u not in bad and v not in bad: epos[(u,v)]=0.375*(Q[u]+Q[v])+0.125*(Q[os[0]]+Q[os[1]])
        else: epos[(u,v)]=0.5*(Q[u]+Q[v])
    # build output per original (unwelded) vertex ids so UV seams are kept
    outP=[Qn[inv[i]] for i in range(len(P))]; outUV=list(UV); outJ=list(J); outW=list(W); outN=None if N is None else list(N)
    mid={}
    def blendw(a,b):
        acc={}
        for i in (a,b):
            for c in range(4):
                if W[i,c]>0: acc[int(J[i,c])]=acc.get(int(J[i,c]),0)+0.5*W[i,c]
        top=sorted(acc.items(),key=lambda t:-t[1])[:4]; s=sum(v for _,v in top)
        jj=np.zeros(4); ww=np.zeros(4)
        for c,(k,v) in enumerate(top): jj[c]=k; ww[c]=v/s
        return jj,ww
    def m(a,b):
        k=(min(a,b),max(a,b))
        if k not in mid:
            wu,wv=inv[a],inv[b]; mid[k]=len(outP)
            outP.append(epos[(min(wu,wv),max(wu,wv))]); outUV.append(0.5*(UV[a]+UV[b]))
            jj,ww=blendw(a,b); outJ.append(jj); outW.append(ww)
            if outN is not None:                   # normals: interpolate the authored ones, so the shading (and any seams) stay as designed
                n=N[a]+N[b]; ln=np.linalg.norm(n); outN.append(n/ln if ln>1e-6 else N[a])
        return mid[k]
    NI=[]
    for a,b,c in I:
        ab,bc,ca=m(a,b),m(b,c),m(c,a)
        NI+=[[a,ab,ca],[ab,b,bc],[ca,bc,c],[ab,bc,ca]]
    res=(np.array(outP),np.array(outUV),np.array(outJ),np.array(outW),np.array(NI))
    return res if outN is None else res+(np.array(outN),)
def smooth_normals(P,I):
    key=np.round(P/1e-6).astype(np.int64); _,inv=np.unique(key,axis=0,return_inverse=True); inv=inv.ravel()
    fn=np.cross(P[I[:,1]]-P[I[:,0]],P[I[:,2]]-P[I[:,0]]); acc=np.zeros((inv.max()+1,3))
    for c in range(3): np.add.at(acc,inv[I[:,c]],fn)
    acc/=np.linalg.norm(acc,axis=1,keepdims=True)+1e-12; return acc[inv]
if __name__=='__main__':
    SRC,OUT=sys.argv[1],sys.argv[2]
    g,pr,_=load(SRC); raw=open(SRC,'rb').read(); l=struct.unpack('<I',raw[12:16])[0]; sj=json.loads(raw[20:20+l]); blob=g.binary_blob()
    names=[mm.name for mm in g.materials]
    H=pr[names.index('Material__79')]
    head=(H['P'][H['I']][:,:,1]>1.9).all(1)
    # split: head triangles get subdivided, the rest (legs) stay as they are
    Ih=H['I'][head]; Il=H['I'][~head]
    used=np.unique(Ih); remap=-np.ones(len(H['P']),int); remap[used]=np.arange(len(used))
    P,UV,J,W,I=loop_subdivide(H['P'][used].astype(float),H['UV'][used],H['J'][used],H['W'][used],remap[Ih])
    N=smooth_normals(P,I)
    usedl=np.unique(Il); rl=-np.ones(len(H['P']),int); rl[usedl]=np.arange(len(usedl))+len(P)
    H['P']=np.vstack([P,H['P'][usedl]]).astype(np.float32); H['UV']=np.vstack([UV,H['UV'][usedl]])
    H['J']=np.vstack([J,H['J'][usedl]]); H['W']=np.vstack([W,H['W'][usedl]]).astype(np.float32)
    H['N']=np.vstack([N,H['N'][usedl]]); H['I']=np.vstack([I,rl[Il]])
    print('head tris',len(Ih),'->',len(I),'verts now',len(H['P']))
    for d in pr:
        if 'N' not in d: d['N']=np.tile([0,0,1.0],(len(d['P']),1))
    print('wrote',OUT,write(sj,blob,pr,OUT,'jak-model-swap (head subdivided)'))
