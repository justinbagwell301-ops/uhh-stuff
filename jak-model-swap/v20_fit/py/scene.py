import numpy as np, cv2
from model import LAB
class Scene:
    """Point-sampled scene whose head-mesh samples follow the (deformable) welded head vertices."""
    def __init__(self, P, head, density=0.0016, rng=np.random.default_rng(0)):
        self.P = P; self.head = head; self.groups = []
        for i, d in enumerate(P):
            X = d['POSITION'].astype(np.float64); I = d['I']
            I = I[X[I].max(axis=1)[:, 1] > 1.9]
            if not len(I): continue
            if i == head.pi:
                X = head.V; I = head.inv[I]          # welded indexing
            A, B, C = X[I[:, 0]], X[I[:, 1]], X[I[:, 2]]
            area = 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1)
            n = np.maximum(1, np.ceil(area / density ** 2)).astype(int)
            ti = np.repeat(np.arange(len(I)), n)
            u = rng.random(len(ti)); v = rng.random(len(ti)); s = u + v > 1; u[s] = 1 - u[s]; v[s] = 1 - v[s]
            self.groups.append(dict(i=i, I=I, ti=ti, u=u, v=v, lab=LAB.get(d['mat'], 8), X=X))
    def points(self, Vhead=None):
        pts, lab = [], []
        for g in self.groups:
            X = Vhead if (g['i'] == self.head.pi and Vhead is not None) else g['X']
            I = g['I']; A, B, C = X[I[g['ti'], 0]], X[I[g['ti'], 1]], X[I[g['ti'], 2]]
            pts.append(A + g['u'][:, None] * (B - A) + g['v'][:, None] * (C - A)); lab.append(np.full(len(g['ti']), g['lab'], np.uint8))
        return np.vstack(pts), np.concatenate(lab)
def zbuffer(pts, lab, R, t, f, cx, cy, W, H):
    Xc = pts @ R.T + t; z = Xc[:, 2]
    u = np.round(f * Xc[:, 0] / z + cx).astype(np.int64); v = np.round(f * Xc[:, 1] / z + cy).astype(np.int64)
    ok = np.where((u >= 0) & (u < W) & (v >= 0) & (v < H) & (z > 0))[0]
    idx = v[ok] * W + u[ok]
    dep = np.full(W * H, np.inf); np.minimum.at(dep, idx, z[ok])
    order = np.argsort(-z[ok]); L = np.zeros(W * H, np.uint8); L[idx[order]] = lab[ok][order]
    return dep.reshape(H, W), L.reshape(H, W)
