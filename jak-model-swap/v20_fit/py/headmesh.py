import numpy as np, glb, scipy.sparse as sp
from model import weld
class Head:
    """Welded HeadLegs mesh (prim Material__79) with adjacency."""
    def __init__(self, P):
        self.pi = [i for i, d in enumerate(P) if d['mat'] == 'Material__79'][0]
        d = P[self.pi]; X = d['POSITION'].astype(np.float64)
        first, inv = weld(X); self.inv = inv; self.V = X[first]; self.F = inv[d['I']]
        F = self.F; n = len(self.V)
        e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); fid = np.tile(np.arange(len(F)), 3)
        es = np.sort(e, 1); key = es[:, 0] * n + es[:, 1]
        order = np.argsort(key); ks = key[order]
        # edges shared by exactly two faces
        uniq, idx, cnt = np.unique(ks, return_index=True, return_counts=True)
        two = cnt == 2
        self.E = es[order][idx[two]]; self.EF = np.stack([fid[order][idx[two]], fid[order][idx[two] + 1]], 1)
        A = sp.coo_matrix((np.ones(len(es)), (es[:, 0], es[:, 1])), shape=(n, n)).tocsr()
        A = ((A + A.T) > 0).astype(np.float64); self.A = A
        deg = np.asarray(A.sum(1)).ravel(); self.L = sp.diags(np.ones(n)) - sp.diags(1 / np.maximum(deg, 1)) @ A
    def face_normals(self, V=None):
        V = self.V if V is None else V; F = self.F
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    def vert_normals(self, V=None):
        V = self.V if V is None else V; F = self.F
        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        vn = np.zeros_like(V)
        for k in range(3): np.add.at(vn, F[:, k], fn)
        return vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12)
