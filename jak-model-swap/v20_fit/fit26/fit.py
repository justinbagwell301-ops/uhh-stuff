"""v26 lower-head fit: smooth symmetric deformation of the head mesh so its occluding contours match
hand-traced video outlines (profile, face sides, jaw) under the corrected poses (track26)."""
import numpy as np, json, sys, cv2, time
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
sys.path.insert(0,'/home/user/work/py')
import glb
from headmesh import Head
TRK=json.load(open('/home/user/work/fit26/track26.json')); TR=json.load(open('/home/user/work/fit26/traces.json'))
def ss(x,a,b):
    t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def region(V):
    x,y,z=np.abs(V[:,0]),V[:,1],V[:,2]
    w=np.ones(len(V))
    w*=1-ss(y,2.40,2.45)                                   # eyes and above fixed
    lips=(1-ss(x,0.065,0.09))*ss(y,2.285,2.30)*(1-ss(y,2.36,2.38))*ss(z,0.24,0.28)
    nose=(1-ss(x,0.05,0.07))*ss(y,2.36,2.38)*ss(z,0.26,0.30)
    w*=1-np.maximum(lips,nose)
    w*=1-ss(x,0.20,0.23)                                    # ear / side of head
    w*=1-ss(-z,0.06,0.12)*ss(y,2.30,2.36)                  # back of head under hair
    return np.clip(w,0,1)
class Fit:
    def __init__(self, src):
        J,B,P=glb.prims(src); self.P=P; h=Head(P); self.h=h
        nc,lab=connected_components(h.A,directed=False); big=np.argmax(np.bincount(lab)); self.hv=lab==big
        self.V0=h.V.copy(); self.F=h.F[self.hv[h.F[:,0]]]
        self.w=region(self.V0)*self.hv
        self.free=np.where(self.w>0.005)[0]; self.idx=-np.ones(len(self.V0),int); self.idx[self.free]=np.arange(len(self.free))
        # mirror partners
        V=self.V0; kd=cKDTree(V); d,j=kd.query(V*[-1,1,1]); self.mir=np.where(d<0.003,j,-1)
        # edges
        F=self.F; e=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]); es=np.sort(e,1); n=len(V)
        key=es[:,0]*n+es[:,1]; fid=np.tile(np.arange(len(F)),3); o=np.argsort(key); ks=key[o]
        u,ix,cnt=np.unique(ks,return_index=True,return_counts=True); two=cnt==2
        self.E=es[o][ix[two]]; self.EF=np.stack([fid[o][ix[two]],fid[o][ix[two]+1]],1)
        A=sp.coo_matrix((np.ones(len(es)*2),(np.r_[es[:,0],es[:,1]],np.r_[es[:,1],es[:,0]])),shape=(n,n)).tocsr(); A.data[:]=1
        deg=np.asarray(A.sum(1)).ravel(); self.L=(sp.eye(n)-sp.diags(1/np.maximum(deg,1))@A).tocsr()
        # dense samples of the other parts for occlusion (only parts near the head)
    def contours(self, V, cam, region_only=True):
        R=np.array(cam['R']); t=np.array(cam['t']); C=-R.T@t; F=self.F
        fc=V[F].mean(1); fn=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]])
        s=np.sign(((C-fc)*fn).sum(1))
        E=self.E; m=s[self.EF[:,0]]!=s[self.EF[:,1]]; E=E[m]
        if region_only: E=E[(self.w[E[:,0]]>0.05)|(self.w[E[:,1]]>0.05)]
        Pm=(V[E[:,0]]+V[E[:,1]])/2
        # visibility: z-buffer of the head mesh triangles via dense splat
        uv,z=self.project(cam,Pm)
        zb=self.zbuf(V,cam)
        iu=np.clip(np.round(uv[:,0]).astype(int),0,cam['W']-1); iv=np.clip(np.round(uv[:,1]).astype(int),0,cam['H']-1)
        from scipy.ndimage import minimum_filter
        vis=z<=minimum_filter(zb,5)[iv,iu]+0.02
        return E[vis],uv[vis]
    def zbuf(self,V,cam):
        key=(id(V),cam['t'][0])
        if getattr(self,'_zk',None)==key: return self._zb
        F=self.F; T=V[F]; rng=np.random.default_rng(0)
        A=np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1)/2
        n=np.maximum(1,np.ceil(A/0.0025**2)).astype(int); ti=np.repeat(np.arange(len(F)),n)
        a=rng.random(len(ti)); b=rng.random(len(ti)); f=a+b>1; a[f]=1-a[f]; b[f]=1-b[f]
        P=T[ti,0]+a[:,None]*(T[ti,1]-T[ti,0])+b[:,None]*(T[ti,2]-T[ti,0])
        uv,z=self.project(cam,P); W,H=cam['W'],cam['H']
        iu=np.round(uv[:,0]).astype(int); iv=np.round(uv[:,1]).astype(int); ok=(iu>=0)&(iu<W)&(iv>=0)&(iv<H)
        zb=np.full((H,W),np.inf); np.minimum.at(zb,(iv[ok],iu[ok]),z[ok])
        self._zk=key; self._zb=zb; return zb
    @staticmethod
    def project(cam,X):
        R=np.array(cam['R']); t=np.array(cam['t']); Xc=X@R.T+t
        return np.c_[cam['f']*Xc[:,0]/Xc[:,2]+cam['W']/2,cam['f']*Xc[:,1]/Xc[:,2]+cam['H']/2],Xc[:,2]
    @staticmethod
    def jac(cam,X):
        R=np.array(cam['R']); t=np.array(cam['t']); Xc=X@R.T+t; f=cam['f']; z=Xc[:,2]
        Jc=np.zeros((len(X),2,3)); Jc[:,0,0]=f/z; Jc[:,0,2]=-f*Xc[:,0]/z**2; Jc[:,1,1]=f/z; Jc[:,1,2]=-f*Xc[:,1]/z**2
        return Jc@R
    def data_rows(self, V, R=45, verbose=False):
        rows=[]; rhs=[]; rep={}
        for fr,segs in TR.items():
            cam=TRK[fr]; E,uv=self.contours(V,cam); 
            if not len(E): continue
            kd=cKDTree(uv); Pm=(V[E[:,0]]+V[E[:,1]])/2; Jm=self.jac(cam,Pm)
            for seg in segs:
                poly=np.array(seg['pts'],float); L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(poly,axis=0),axis=1))]
                s=np.arange(0,L[-1]+1e-6,3.0); Q=np.c_[np.interp(s,L,poly[:,0]),np.interp(s,L,poly[:,1])]
                Tg=np.gradient(Q,axis=0); Tg/=np.linalg.norm(Tg,axis=1,keepdims=True)+1e-9; Nq=np.c_[Tg[:,1],-Tg[:,0]]
                res=[]
                for q,n,tg in zip(Q,Nq,Tg):
                    ii=kd.query_ball_point(q,R)
                    if not ii: continue
                    d=uv[ii]-q; along=np.abs(d@tg); ok=along<4
                    if not ok.any(): continue
                    ii=np.array(ii)[ok]; d=d[ok]; k=ii[np.argmin(np.abs(d@n))]
                    r=(uv[k]-q)@n; res.append(r)
                    g=n@Jm[k]                     # d r / d P (3,)
                    a,b=E[k]
                    rows.append((a,b,g*seg['conf'])); rhs.append(-r*seg['conf'])
                if res: rep.setdefault(fr,[]).extend(res)
        return rows,np.array(rhs),{k:np.median(np.abs(v)).round(1) for k,v in rep.items()}
    def solve(self, iters=6, lam_lap=40.0, lam_bi=6.0, lam_sym=30.0, lam_lock=200.0, lam_fair=0.0, fairzone=None, step=1.0, extra=None):
        V=self.V0.copy(); nf=len(self.free); idx=self.idx; Fr=self.free
        L=self.L; Lf=L[Fr][:,Fr]
        for it in range(iters):
            rows,rhs,rep=self.data_rows(V)
            # data matrix (3 unknowns per free vertex)
            I=[];Jc=[];Vv=[]
            for r,(a,b,g) in enumerate(rows):
                for vtx in (a,b):
                    if idx[vtx]<0: continue
                    for c in range(3): I.append(r); Jc.append(3*idx[vtx]+c); Vv.append(0.5*g[c])
            Ad=sp.csr_matrix((Vv,(I,Jc)),shape=(len(rows),3*nf))
            # regularisers on the increment dD (Gauss-Newton on total displacement D=V-V0)
            D=V-self.V0
            K3=lambda M: sp.kron(M,sp.eye(3)).tocsr()
            Llap=K3(Lf)*lam_lap
            bl=-(Llap@D[Fr].ravel())
            LL=(L@L)[Fr][:,Fr]; Lbi=K3(LL)*lam_bi
            # fairness of the result in the fair zone (bi-Laplacian of positions)
            wf=np.zeros(nf) if fairzone is None else fairzone[Fr]
            Lb=sp.diags(np.repeat(wf,3))@K3(LL)*lam_fair
            pos_bi=(L@(L@V))[Fr].ravel()
            bb=-(Lb@np.zeros(3*nf)) - np.repeat(wf,3)*lam_fair*pos_bi
            bbi=-(Lbi@D[Fr].ravel())
            # symmetry: D_i = M D_mir(i)
            pr=[(i,self.mir[v]) for i,v in enumerate(Fr) if self.mir[v]>=0 and idx[self.mir[v]]>=0 and self.mir[v]!=v]
            Is=[];Js=[];Vs=[];bs=[]; r=0
            for i,jv in pr:
                j=idx[jv]
                for c,sg in zip(range(3),(-1,1,1)):
                    Is+= [r,r]; Js+=[3*i+c,3*j+c]; Vs+=[lam_sym,-lam_sym*sg]; bs.append(-lam_sym*(D[Fr[i],c]-sg*D[jv,c])); r+=1
            Asym=sp.csr_matrix((Vs,(Is,Js)),shape=(r,3*nf))
            wl=np.repeat((1-self.w[Fr])**2,3)*lam_lock; Alock=sp.diags(wl); blk=-wl*D[Fr].ravel()
            mats=[Ad,Llap,Lbi,Lb,Asym,Alock]; rh=[rhs,bl,bbi,bb,np.array(bs),blk]
            if extra is not None:
                Ae,be=extra(V,Fr,idx); mats.append(Ae); rh.append(be)
            A=sp.vstack(mats).tocsr(); b=np.concatenate(rh)
            x=spsolve((A.T@A+1e-6*sp.eye(3*nf)).tocsc(),A.T@b)
            V=V.copy(); V[Fr]+=step*x.reshape(-1,3)
            print('iter',it,'data rows',len(rows),'median |r| per frame',rep,'max move',np.abs(V-self.V0).max().round(4),flush=True)
        return V
if __name__=='__main__':
    f=Fit('/home/user/work/v23.glb'); print('free verts',len(f.free))
    V=f.solve(iters=int(sys.argv[1]) if len(sys.argv)>1 else 4)
    np.save('/home/user/work/fit26/out/V_try.npy',V)
