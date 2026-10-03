import numpy as np, glb
LAB = {'Material__79': 1, 'Material__74': 2, 'Material__75': 2, 'Material__76': 3, 'Material__55': 4, 'Material__56': 4,
       'Material__57': 4, 'Material__0': 5, 'Material__1': 5, 'Material__78': 6, 'Material__77': 7}
# 1 skin(head/legs) 2 eye 3 brow 4 goggles 5 hair 6 teeth 7 earrings 8 other body
def weld(X, tol=1e-5):
    key = np.round(X / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return first, inv.ravel()
class Model:
    def __init__(self, path):
        self.J, self.BIN, self.P = glb.prims(path)
        self.head_i = [i for i, d in enumerate(self.P) if d['mat'] == 'Material__79'][0]
        self.build()
    def build(self, rng=np.random.default_rng(0), density=0.0016):
        pts, lab, tri_of = [], [], []
        for i, d in enumerate(self.P):
            X = d['POSITION'].astype(np.float64); I = d['I']
            keep = X[I].max(axis=1)[:, 1] > 1.9          # only upper body / head matters
            I = I[keep]
            if not len(I): continue
            A = X[I[:, 0]]; B = X[I[:, 1]]; C = X[I[:, 2]]
            area = 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1)
            n = np.maximum(1, np.ceil(area / density ** 2)).astype(int)
            ti = np.repeat(np.arange(len(I)), n)
            u = rng.random(len(ti)); v = rng.random(len(ti)); s = u + v > 1; u[s] = 1 - u[s]; v[s] = 1 - v[s]
            p = A[ti] + u[:, None] * (B - A)[ti] + v[:, None] * (C - A)[ti]
            pts.append(np.vstack([p, A, B, C])); L = LAB.get(d['mat'], 8)
            lab.append(np.full(len(p) + 3 * len(I), L, np.uint8))
        self.pts = np.vstack(pts); self.lab = np.concatenate(lab)
    def render(self, R, t, f, cx, cy, W, H, pts=None):
        P = self.pts if pts is None else pts
        Xc = P @ R.T + t; z = Xc[:, 2]
        u = np.round(f * Xc[:, 0] / z + cx).astype(np.int64); v = np.round(f * Xc[:, 1] / z + cy).astype(np.int64)
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (z > 0)
        idx = v[ok] * W + u[ok]; zz = z[ok]; ll = self.lab[ok]
        order = np.argsort(-zz)                       # far first, near last wins
        lab = np.zeros(W * H, np.uint8); dep = np.full(W * H, np.inf)
        lab[idx[order]] = ll[order]; dep[idx[order]] = zz[order]
        return lab.reshape(H, W), dep.reshape(H, W)

def render_idx(M, R, t, f, cx, cy, W, H):
    Xc = M.pts @ R.T + t; z = Xc[:, 2]
    u = np.round(f * Xc[:, 0] / z + cx).astype(np.int64); v = np.round(f * Xc[:, 1] / z + cy).astype(np.int64)
    ok = np.where((u >= 0) & (u < W) & (v >= 0) & (v < H) & (z > 0))[0]
    idx = v[ok] * W + u[ok]; order = np.argsort(-z[ok])
    buf = np.full(W * H, -1, np.int64); buf[idx[order]] = ok[order]
    buf = buf.reshape(H, W)
    lab = np.where(buf >= 0, M.lab[np.maximum(buf, 0)], 0).astype(np.uint8)
    return lab, buf
def feature_points(M, lab, buf, labels=(2, 4)):
    """3D sample points lying on the boundary of the given labels (eye / goggle outlines)."""
    out = []
    for L in labels:
        m = (lab == L).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        b = m - cv2.erode(m, np.ones((3, 3), np.uint8))
        ys, xs = np.nonzero(b)
        ii = buf[ys, xs]; ii = ii[ii >= 0]
        out.append(ii)
    return np.unique(np.concatenate(out))
import cv2
