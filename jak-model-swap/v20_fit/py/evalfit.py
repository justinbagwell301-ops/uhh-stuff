import numpy as np, json, sys, glb
sys.path.insert(0, '/home/user/work/py')
from fit7 import maps, seg_obs, TR, KP
from fit4 import Samples
from headmesh import Head
from scene import Scene
from fit5 import lipzone
from fit6 import sample_normals
def ss(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
class Evaluator:
    def __init__(self, P, head, w):
        self.head = head; self.S = Scene(P, head); self.smp = Samples(self.S, head, w)
        self.wfit = np.where(lipzone(self.smp.rest), 0, self.smp.w)
    def __call__(self, V):
        pts, _ = self.S.points(V); nrm = sample_normals(self.S, self.head, V, len(pts)); out = {}
        for fr, segs in TR.items():
            po = KP[fr]; R = np.array(po['R']); t = np.array(po['t']); f = po['f']
            M, bf = maps(pts, nrm, self.smp, self.wfit, R, t, f); ds = []
            for seg in segs:
                obs = seg_obs(seg, M[seg['type']], bf, R, t, f)
                ds += [abs(o[2]) for o in obs]
            out[fr] = float(np.median(ds)) if ds else np.nan
        return out
def relax(head, D, w, it=20, keep=0.5):
    """smooth the displacement field inside the free region; fixed region stays put."""
    A = head.A; deg = np.asarray(A.sum(1)).ravel(); m = (w > 0.01)[:, None]
    for _ in range(it):
        Dn = (A @ D) / np.maximum(deg, 1)[:, None]; D = np.where(m, keep * D + (1 - keep) * Dn, 0)
    return D
def local_fair(head, V, V0, w, thr=10, rings=3, iters=8, lam=0.5, mu=-0.53):
    from crease import dihedral
    fn0 = head.face_normals(V0); fn1 = head.face_normals(V); E = head.E; EF = head.EF
    a0 = np.degrees(np.arccos(np.einsum('ij,ij->i', fn0[EF[:, 0]], fn0[EF[:, 1]]).clip(-1, 1)))
    a1 = np.degrees(np.arccos(np.einsum('ij,ij->i', fn1[EF[:, 0]], fn1[EF[:, 1]]).clip(-1, 1)))
    bad = (a1 - a0 > thr) & (w[E[:, 0]] > 0.05)
    m = np.zeros(len(V), bool); m[E[bad].ravel()] = True
    A = head.A
    for _ in range(rings): m = m | (A @ m.astype(float) > 0)
    deg = np.asarray(A.sum(1)).ravel(); bw = (m * np.minimum(1, w / 0.3))[:, None]
    X = V.copy()
    for _ in range(iters):
        for k in (lam, mu):
            Lx = (A @ X) / np.maximum(deg, 1)[:, None] - X; X = X + k * bw * Lx
    return X, m.sum()
