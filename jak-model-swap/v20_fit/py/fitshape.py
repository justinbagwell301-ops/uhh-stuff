import numpy as np, json, cv2, sys, glb
sys.path.insert(0, '/home/user/work/py')
import cam
from headmesh import Head
from scene import Scene, zbuffer
from contour import weights, contour, search, SC
from solve import solve
from scipy.spatial import cKDTree
KP = json.load(open('/home/user/work/trk/keyposes.json')); TR = json.load(open('/home/user/work/trk/traces.json'))
AUTO = ['4', '9', '61', '64', '67', '70', '121', '13']        # frames where the nose / lips are against the background
def inner_zone(p):
    return (np.abs(p[:, 0]) < 0.11) & (p[:, 1] > 2.285) & (p[:, 1] < 2.40) & (p[:, 2] > 0.22)
def all_contour(head, V, w, R, t, f, dep):
    C = -R.T @ t; F = head.F; fn = head.face_normals(V); cen = V[F].mean(1)
    s = np.einsum('ij,ij->i', fn, C - cen) > 0
    E = head.E[s[head.EF[:, 0]] != s[head.EF[:, 1]]]
    E = E[(w[E[:, 0]] > 0.25) & (w[E[:, 1]] > 0.25) & (V[E[:, 0], 1] > 2.12)]
    p = 0.5 * (V[E[:, 0]] + V[E[:, 1]]); vn = head.vert_normals(V); n3 = vn[E[:, 0]] + vn[E[:, 1]]
    nn = np.linalg.norm(n3, axis=1); ok = nn > 1e-6; E, p, n3 = E[ok], p[ok], n3[ok] / nn[ok, None]
    uv, z = cam.proj(p, R, t, f); uv2, _ = cam.proj(p + 0.01 * n3, R, t, f)
    nd = uv2 - uv; nd /= np.linalg.norm(nd, axis=1, keepdims=True) + 1e-9
    H, W = dep.shape; ui = np.clip(np.round(uv).astype(int), 0, [W - 1, H - 1])
    vis = (z <= dep[ui[:, 1], ui[:, 0]] + 0.06) & np.all(np.isfinite(nd), 1)
    return E[vis], p[vis], uv[vis], nd[vis]
def ray_poly(uv, n, poly, smax=45):
    """signed distance along n from uv to the polyline (full-res px), nan if no hit."""
    out = np.full(len(uv), np.nan)
    A = poly[:-1]; B = poly[1:]
    for i in range(len(uv)):
        best = np.nan
        for a, b in zip(A, B):
            d = b - a; M = np.array([[n[i, 0], -d[0]], [n[i, 1], -d[1]]])
            if abs(np.linalg.det(M)) < 1e-9: continue
            s, u = np.linalg.solve(M, a - uv[i])
            if 0 <= u <= 1 and abs(s) <= smax:
                seg_n = np.array([d[1], -d[0]]) / (np.linalg.norm(d) + 1e-9)
                if abs(seg_n @ n[i]) < 0.5: continue
                if np.isnan(best) or abs(s) < abs(best): best = s
        out[i] = best
    return out
def mirror_map(V):
    tree = cKDTree(V); d, j = tree.query(V * np.array([-1, 1, 1])); return j, d
def gather(head, V, w, S):
    pts, lab = S.points(V); obs = []; stats = {}
    for fr, tr in TR.items():
        po = KP[fr]; R = np.array(po['R']); t = np.array(po['t']); f = po['f']
        dep, _ = zbuffer(pts, lab, R, t, f, cam.W / 2, cam.H / 2, cam.W, cam.H)
        E, p, uv, nd = all_contour(head, V, w, R, t, f, dep)
        keep = ~inner_zone(p); E, p, uv, nd = E[keep], p[keep], uv[keep], nd[keep]
        s = ray_poly(uv, nd, np.array(tr['pts'], float)); ok = np.isfinite(s)
        if ok.sum():
            obs.append(dict(E=E[ok], p=p[ok], n=nd[ok], delta=s[ok] * SC, conf=np.full(ok.sum(), tr['conf']), R=R, t=t, f=f))
        stats[fr] = (int(ok.sum()), float(np.median(np.abs(s[ok]))) if ok.sum() else 0)
    for fr in AUTO:
        po = KP[fr]; R = np.array(po['R']); t = np.array(po['t']); f = po['f']
        v = cv2.resize(cv2.imread(f'/home/user/work/fr/f_{int(fr):03d}.png'), None, fx=SC, fy=SC, interpolation=cv2.INTER_AREA); H, W = v.shape[:2]
        dep, _ = zbuffer(pts, lab, R, t, f * SC, cam.W / 2 * SC, cam.H / 2 * SC, W, H)
        c = contour(head, V, w, R, t, f, dep)
        if not len(c['uv']): continue
        keep = (c['p'][:, 1] >= 2.285) & (c['p'][:, 2] > 0.22)
        if not keep.sum(): continue
        labimg = cv2.cvtColor(v, cv2.COLOR_BGR2LAB).astype(np.float32)
        ref = np.array([126., 140., 150.])
        off, st, sk = search(labimg, ref, c['uv'][keep], c['n'][keep], 12, 12, 6)
        g = (st > 10) & (sk > 0.2)
        if g.sum():
            obs.append(dict(E=c['E'][keep][g], p=c['p'][keep][g], n=c['n'][keep][g], delta=off[g], conf=np.full(g.sum(), 0.7), R=R, t=t, f=f))
        stats['auto' + fr] = (int(g.sum()), float(np.median(np.abs(off[g]))) if g.sum() else 0)
    return obs, stats
def smooth_field(head, D, w, it=10):
    A = head.A; deg = np.asarray(A.sum(1)).ravel(); m = w > 0.01
    for _ in range(it):
        Dn = (A @ D) / np.maximum(deg, 1)[:, None]
        D = np.where(m[:, None], 0.5 * D + 0.5 * Dn, D)
    return D * np.minimum(1, w / 0.05)[:, None].clip(0, 1)
if __name__ == '__main__':
    J, BIN, P = glb.prims('/home/user/work/v18.glb'); head = Head(P)
    eyes = np.vstack([d['POSITION'] for d in P if d['mat'] in ('Material__74', 'Material__75')])
    V0 = head.V.copy(); w = weights(V0, eyes); S = Scene(P, head); mj, md = mirror_map(V0)
    print('mirror max dist', md.max().round(4), 'mean', md.mean().round(5))
    V = V0.copy(); iters = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    lamL = float(sys.argv[2]) if len(sys.argv) > 2 else 1500
    for it in range(iters):
        obs, stats = gather(head, V, w, S)
        print('iter', it, {k: v for k, v in stats.items()}, flush=True)
        D = solve(head, V, w, obs, lam_L=lamL, lam_fix=8000, lam_0=20)
        D = 0.5 * (D + D[mj] * np.array([-1, 1, 1]))            # left-right symmetric
        D = smooth_field(head, D, w)
        print('   max move', np.abs(D).max(0).round(4), 'max |d|', np.linalg.norm(D, axis=1).max().round(4), flush=True)
        V = V + D
        np.save('/home/user/work/trk/V_fit.npy', V)
