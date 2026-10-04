"""General smooth, mirror-symmetric reshaping of model parts so their outlines match traced video outlines."""
import numpy as np, json, sys, cv2, glb
sys.path.insert(0, '/home/user/work/py')
import cam
from scipy.spatial import cKDTree
T = json.load(open('/home/user/work/trk/track_final.json')); SC = 0.5; W, H = 1086, 872
def ss(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
class Model:
    def __init__(self, path, mats, wfn, density=0.0025, rng=np.random.default_rng(0)):
        J, B, P = glb.prims(path); self.P = P; self.path = path
        self.pi = [i for i, d in enumerate(P) if d['mat'] in mats]
        self.Vp = {i: P[i]['POSITION'].astype(float) for i in self.pi}
        self.Wp = {i: wfn(self.Vp[i], P[i]['mat']) for i in self.pi}
        S = []; lab = []; src = []
        for i, d in enumerate(P):
            X = d['POSITION'].astype(float); I = d['I']; I = I[X[I].max(axis=1)[:, 1] > 1.9]
            if not len(I): continue
            A, Bv, C = X[I[:, 0]], X[I[:, 1]], X[I[:, 2]]
            area = 0.5 * np.linalg.norm(np.cross(Bv - A, C - A), axis=1); n = np.maximum(1, np.ceil(area / density ** 2)).astype(int)
            ti = np.repeat(np.arange(len(I)), n); u = rng.random(len(ti)); v = rng.random(len(ti)); s = u + v > 1; u[s] = 1 - u[s]; v[s] = 1 - v[s]
            S.append(dict(i=i, I=I, ti=ti, u=u, v=v)); lab.append(np.full(len(ti), 1 if i in self.pi else 2, np.uint8))
        self.groups = S; self.lab = np.concatenate(lab)
    def points(self, Vp):
        out = []
        for g in self.groups:
            X = Vp[g['i']] if g['i'] in Vp else self.P[g['i']]['POSITION'].astype(float)
            I = g['I']; A, B, C = X[I[g['ti'], 0]], X[I[g['ti'], 1]], X[I[g['ti'], 2]]
            out.append(A + g['u'][:, None] * (B - A) + g['v'][:, None] * (C - A))
        return np.vstack(out)
    def sample_weights(self):
        out = []
        for g in self.groups:
            if g['i'] in self.Wp:
                w = self.Wp[g['i']]; I = g['I']; ti = g['ti']
                out.append(w[I[ti, 0]] * (1 - g['u'] - g['v']) + w[I[ti, 1]] * g['u'] + w[I[ti, 2]] * g['v'])
            else: out.append(np.zeros(len(g['ti'])))
        return np.concatenate(out)
class Field:
    def __init__(self, Vall, wall, sigma, n):
        cand = Vall[(wall > 0.3) & (Vall[:, 0] <= 0.0)]
        sel = [0]; d = np.linalg.norm(cand - cand[0], axis=1)
        for _ in range(n - 1): j = int(np.argmax(d)); sel.append(j); d = np.minimum(d, np.linalg.norm(cand - cand[j], axis=1))
        self.c = cand[sel]; self.s = sigma; self.K = 3 * len(self.c)
    def basis(self, X, w):
        B = np.zeros((len(X), 3, self.K)); s2 = 2 * self.s ** 2; M = np.array([-1., 1., 1.])
        for k, c in enumerate(self.c):
            g = np.exp(-np.sum((X - c) ** 2, 1) / s2); gm = np.exp(-np.sum((X - c * M) ** 2, 1) / s2)
            for j in range(3): B[:, j, 3 * k + j] = g + M[j] * gm
        return B * w[:, None, None]
    def smooth_rows(self, lam):
        R = []
        for i in range(len(self.c)):
            for j in range(i + 1, len(self.c)):
                if np.linalg.norm(self.c[i] - self.c[j]) < 2.2 * self.s:
                    r = np.zeros((3, self.K))
                    for q in range(3): r[q, 3 * i + q] = 1; r[q, 3 * j + q] = -1
                    R.append(r)
        return np.vstack(R) * lam if R else np.zeros((0, self.K))
def resample(poly, step):
    poly = np.array(poly, float); sl = np.linalg.norm(np.diff(poly, axis=0), axis=1); L = np.concatenate([[0], np.cumsum(sl)])
    s = np.arange(0, L[-1] + 1e-6, step); P = np.stack([np.interp(s, L, poly[:, 0]), np.interp(s, L, poly[:, 1])], 1)
    Tn = np.gradient(P, axis=0); Tn /= np.linalg.norm(Tn, axis=1, keepdims=True) + 1e-9
    return P, np.stack([Tn[:, 1], -Tn[:, 0]], 1)
def outline_pixels(pts, lab, R, t, f):
    Xc = pts @ R.T + t; z = Xc[:, 2]; fs = f * SC
    u = np.round(fs * Xc[:, 0] / z + cam.W / 2 * SC).astype(np.int64); v = np.round(fs * Xc[:, 1] / z + cam.H / 2 * SC).astype(np.int64)
    ok = np.where((u >= 0) & (u < W) & (v >= 0) & (v < H) & (z > 0))[0]; idx = v[ok] * W + u[ok]; order = np.argsort(-z[ok])
    buf = np.full(W * H, -1, np.int64); buf[idx[order]] = ok[order]; buf = buf.reshape(H, W)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        hole = buf < 0; sh = np.roll(np.roll(buf, dy, 0), dx, 1); fill = hole & (sh >= 0)
        # only fill isolated holes (neighbour on opposite side too)
        sh2 = np.roll(np.roll(buf, -dy, 0), -dx, 1); fill &= sh2 >= 0; buf[fill] = sh[fill]
    L = np.where(buf >= 0, lab[np.maximum(buf, 0)], 0)
    part = (L == 1).astype(np.uint8); bg = (L == 0).astype(np.uint8)
    ext = part & cv2.dilate(bg, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(ext); return np.stack([xs, ys], 1).astype(float), buf[ys, xs]
def run(path, mats, wfn, traces, sigma=0.05, n=40, iters=6, lam=30.0, lam_d=60.0, R2=18.0, tag='x', verbose=True):
    M = Model(path, mats, wfn)
    Vall = np.vstack([M.Vp[i] for i in M.pi]); wall = np.concatenate([M.Wp[i] for i in M.pi])
    F = Field(Vall, wall, sigma, n); Sm = F.smooth_rows(lam_d)
    rest = M.points(M.Vp); sw = M.sample_weights(); hs = np.where(sw > 0)[0]; Bs = F.basis(rest[hs], sw[hs])
    Bv = {i: F.basis(M.Vp[i], M.Wp[i]) for i in M.pi}
    TRs = {fr: [resample(np.array(e) * SC, 1.5) for e in polys] for fr, polys in traces.items()}
    a = np.zeros(F.K); hist = []
    for it in range(iters + 1):
        pts = rest.copy(); pts[hs] += Bs @ a
        A_, b_, rep = [], [], {}
        for fr, segs in TRs.items():
            po = T[fr]; R = np.array(po['R']); t = np.array(po['t']); f = po['f']
            px, sid = outline_pixels(pts, M.lab, R, t, f)
            if not len(px): continue
            Q = np.vstack([s[0] for s in segs]); N = np.vstack([s[1] for s in segs])
            tq = cKDTree(Q); tm = cKDTree(px)
            d1, j1 = tm.query(Q, distance_upper_bound=R2); k1 = np.isfinite(d1)
            d2, j2 = tq.query(px, distance_upper_bound=R2); k2 = np.isfinite(d2)
            rows_p, rows_n, rows_q = [], [], []
            for qi in np.where(k1)[0]: rows_p.append(sid[j1[qi]]); rows_n.append(N[qi]); rows_q.append(Q[qi] - px[j1[qi]])
            m2 = np.where(k2)[0][::2]
            for pi_ in m2: rows_p.append(sid[pi_]); rows_n.append(N[j2[pi_]]); rows_q.append(Q[j2[pi_]] - px[pi_])
            if not rows_p: continue
            sp = np.array(rows_p); nn = np.array(rows_n); dq = np.array(rows_q)
            r = np.einsum('ij,ij->i', nn, dq)
            rep[fr] = (float(np.mean(np.abs(r))), int(k1.mean() * 100))
            inpart = np.isin(sp, hs)
            if not inpart.any(): continue
            sp, nn, r = sp[inpart], nn[inpart], r[inpart]
            Jm = jac_pts(pts[sp], R, t, f)
            hidx = np.searchsorted(hs, sp); Bsel = Bs[hidx]
            g = np.einsum('ki,kij->kj', nn, Jm)
            A_.append(np.einsum('kj,kjm->km', g, Bsel)); b_.append(r)
        if verbose: print(tag, 'iter', it, ' '.join(f'{k}:{v[0]:.1f}/{v[1]}%' for k, v in rep.items()), flush=True)
        hist.append(rep)
        if it == iters or not A_: break
        A = np.vstack(A_); b = np.concatenate(b_)
        Af = np.vstack([A, lam * np.eye(F.K), Sm]); bf = np.concatenate([b + A @ a, np.zeros(F.K), np.zeros(len(Sm))])
        a_new = np.linalg.lstsq(Af, bf, rcond=None)[0]; a = a + 0.8 * (a_new - a)
    newV = {i: M.Vp[i] + Bv[i] @ a for i in M.pi}
    return newV, a, hist, M
def jac_pts(p, R, t, f):
    fs = f * SC; Xc = p @ R.T + t; x, y, z = Xc.T
    J = np.zeros((len(p), 2, 3)); J[:, 0, 0] = fs / z; J[:, 0, 2] = -fs * x / z ** 2; J[:, 1, 1] = fs / z; J[:, 1, 2] = -fs * y / z ** 2
    return J @ R
def write_new(src, dst, newV):
    from glbwrite import write
    J, B, P = glb.prims(src); newnorm = {}
    for i, V in newV.items():
        d = P[i]; I = d['I']; X0 = d['POSITION'].astype(float)
        def vn(X):
            key = np.round(X0 / 1e-5).astype(np.int64); _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel()
            fn = np.cross(X[I[:, 1]] - X[I[:, 0]], X[I[:, 2]] - X[I[:, 0]]); acc = np.zeros((inv.max() + 1, 3))
            for k in range(3): np.add.at(acc, inv[I[:, k]], fn)
            n = acc[inv]; return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
        N = d['NORMAL'].astype(float) + vn(V) - vn(X0); newnorm[i] = N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)
    write(src, dst, newV, newnorm)
