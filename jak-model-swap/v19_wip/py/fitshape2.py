import numpy as np, json, cv2, sys, glb
sys.path.insert(0, '/home/user/work/py')
import cam
from headmesh import Head
from scene import Scene
from contour import weights, SC
from solve import jac
from fitshape import gather, inner_zone
from scipy.spatial import cKDTree
M3 = np.array([-1., 1., 1.])
def controls(V, w, n_side=22, n_mid=7, seed=0):
    rng = np.random.default_rng(seed)
    cand = np.where((w > 0.6) & (V[:, 2] > -0.06))[0]
    side = cand[V[cand, 0] < -0.03]; mid = cand[np.abs(V[cand, 0]) < 0.006]
    def fps(ids, n):
        sel = [ids[np.argmin(V[ids, 1])]]
        d = np.linalg.norm(V[ids] - V[sel[0]], axis=1)
        for _ in range(n - 1):
            j = ids[np.argmax(d)]; sel.append(j); d = np.minimum(d, np.linalg.norm(V[ids] - V[j], axis=1))
        return np.array(sel)
    return V[fps(side, n_side)], V[fps(mid, n_mid)]
class Field:
    def __init__(self, V, w, cs, cm, sigma=0.05):
        self.cs, self.cm, self.s, self.w = cs, cm, sigma, w
        self.K = 3 * len(cs) + 2 * len(cm)
    def basis(self, X, wv):
        """B: (n,3,K) so that D(X) = B @ a."""
        n = len(X); B = np.zeros((n, 3, self.K)); s2 = 2 * self.s ** 2
        for k, c in enumerate(self.cs):
            g = np.exp(-np.sum((X - c) ** 2, 1) / s2); gm = np.exp(-np.sum((X - c * M3) ** 2, 1) / s2)
            for j in range(3): B[:, j, 3 * k + j] = g + M3[j] * gm
        o = 3 * len(self.cs)
        for k, c in enumerate(self.cm):
            g = np.exp(-np.sum((X - c) ** 2, 1) / s2)
            B[:, 1, o + 2 * k] = g; B[:, 2, o + 2 * k + 1] = g
        return B * wv[:, None, None]
def fit(head, V, w, obs, F, lam=40.0, lam_d=200.0):
    rows, rhs = [], []
    for o in obs:
        J = jac(o['p'], o['R'], o['t'], o['f']); g = np.einsum('ki,kij->kj', o['n'], J)
        Ba = F.basis(V[o['E'][:, 0]], w[o['E'][:, 0]]); Bb = F.basis(V[o['E'][:, 1]], w[o['E'][:, 1]])
        Bm = 0.5 * (Ba + Bb)
        rows.append(np.einsum('kj,kjm->km', g, Bm) * o['conf'][:, None]); rhs.append(o['delta'] * o['conf'])
    A = np.vstack(rows); b = np.concatenate(rhs)
    A = np.vstack([A, lam * np.eye(F.K)]); b = np.concatenate([b, np.zeros(F.K)])
    # neighbouring control points should move alike
    cs = F.cs; D = []
    for i in range(len(cs)):
        for j in range(i + 1, len(cs)):
            if np.linalg.norm(cs[i] - cs[j]) < 0.09:
                r = np.zeros((3, F.K))
                for q in range(3): r[q, 3 * i + q] = 1; r[q, 3 * j + q] = -1
                D.append(r)
    if D:
        D = np.vstack(D) * lam_d; A = np.vstack([A, D]); b = np.concatenate([b, np.zeros(len(D))])
    a = np.linalg.lstsq(A, b, rcond=None)[0]
    return a
if __name__ == '__main__':
    iters = int(sys.argv[1]); sigma = float(sys.argv[2]); lam = float(sys.argv[3]); tag = sys.argv[4]
    J, BIN, P = glb.prims('/home/user/work/v18.glb'); head = Head(P)
    eyes = np.vstack([d['POSITION'] for d in P if d['mat'] in ('Material__74', 'Material__75')])
    V0 = head.V.copy(); w = weights(V0, eyes); S = Scene(P, head)
    cs, cm = controls(V0, w); F = Field(V0, w, cs, cm, sigma)
    print('controls', len(cs), len(cm), flush=True)
    V = V0.copy()
    for it in range(iters):
        obs, stats = gather(head, V, w, S)
        print('iter', it, ' '.join(f'{k}:{v[0]}/{v[1]:.1f}' for k, v in stats.items()), flush=True)
        a = fit(head, V, w, obs, F, lam=lam)
        Dv = F.basis(V0, w) @ a
        print('   max |d|', np.linalg.norm(Dv, axis=1).max().round(4), flush=True)
        V = V + Dv
        np.save(f'/home/user/work/trk/V_{tag}.npy', V)
    obs, stats = gather(head, V, w, S)
    print('final', ' '.join(f'{k}:{v[0]}/{v[1]:.1f}' for k, v in stats.items()), flush=True)
