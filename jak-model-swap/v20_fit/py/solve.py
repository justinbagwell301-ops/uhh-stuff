import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import lsqr
import cam
SC = 0.5
def jac(p, R, t, f):
    """d(uv)/d(p) at half-res pixel scale, shape (N,2,3)."""
    fs = f * SC; Xc = p @ R.T + t; x, y, z = Xc.T
    J = np.zeros((len(p), 2, 3)); J[:, 0, 0] = fs / z; J[:, 0, 2] = -fs * x / z ** 2; J[:, 1, 1] = fs / z; J[:, 1, 2] = -fs * y / z ** 2
    return J @ R
def solve(head, V, w, obs, lam_L=3.0, lam_fix=50.0, lam_0=0.05, damp=1.0):
    """obs: list of dicts with E (k,2), p (k,3), n (k,2), delta (k,), conf (k,), R, t, f.
    returns displacement (nV,3)."""
    nV = len(V); free = np.where(w > 0.01)[0]; idx = -np.ones(nV, int); idx[free] = np.arange(len(free)); nF = len(free)
    rows, cols, vals, rhs = [], [], [], []; r = 0
    for o in obs:
        J = jac(o['p'], o['R'], o['t'], o['f'])                  # k,2,3
        g = np.einsum('ki,kij->kj', o['n'], J)                    # k,3  d(normal offset)/d(p)
        for k in range(len(g)):
            c = o['conf'][k]
            for a in o['E'][k]:
                if idx[a] < 0: continue
                for j in range(3):
                    rows.append(r); cols.append(3 * idx[a] + j); vals.append(0.5 * g[k, j] * c)
            rhs.append(o['delta'][k] * c * damp); r += 1
    # smoothness: rows of the Laplacian restricted to free vertices (fixed neighbours have zero displacement)
    L = head.L.tocsr()[free][:, free].tocoo()
    for j in range(3):
        rows += list(r + L.row); cols += list(3 * L.col + j); vals += list(lam_L * L.data); r_off = r
        rhs += [0.0] * nF; r += nF
    # pin weakly-free vertices, tiny ridge everywhere
    wf = w[free]; pin = lam_fix * (1 - wf) + lam_0
    for j in range(3):
        rows += list(r + np.arange(nF)); cols += list(3 * np.arange(nF) + j); vals += list(pin); rhs += [0.0] * nF; r += nF
    A = sp.csr_matrix((vals, (rows, cols)), shape=(r, 3 * nF)); b = np.array(rhs)
    sol = lsqr(A, b, atol=1e-8, btol=1e-8, iter_lim=4000)[0]
    D = np.zeros((nV, 3)); D[free] = sol.reshape(-1, 3)
    return D
