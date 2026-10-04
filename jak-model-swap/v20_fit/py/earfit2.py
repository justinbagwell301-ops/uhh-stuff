import numpy as np, json, sys, cv2, glb
sys.path.insert(0, '/home/user/work/py'); sys.path.insert(0, '/home/user/uhh-stuff/jak-model-swap/tools')
import cam, skel
from pdeform import Model, SC, W, H, T
from scipy.optimize import minimize
from scipy.spatial import cKDTree
SRC = sys.argv[1]
J_, B_, P_ = glb.prims(SRC); HL = [d for d in P_ if d['mat'] == 'Material__79'][0]
EJ = [skel.NAMES.index(n) for n in ('Learbase', 'Learmid', 'Rearbase', 'Rearmid')]
WE = (np.isin(HL['JOINTS_0'], EJ) * HL['WEIGHTS_0']).sum(1).astype(float)
PIV = skel.POS[skel.NAMES.index('Learbase')].copy(); TIP = HL['POSITION'][np.argmax(HL['POSITION'][:, 0])].astype(float)
def rot(axis, deg):
    a = np.asarray(axis, float); a /= np.linalg.norm(a); t = np.radians(deg); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
def ear_tf(X, w, p):
    up, back, roll, ls, ts = p; Y = X.copy()
    for side in (1, -1):
        m = (np.sign(X[:, 0]) == side) & (w > 0)
        if not m.any(): continue
        Mx = np.array([side, 1, 1.]); piv = PIV * Mx; ax = (TIP - PIV) * Mx; ax /= np.linalg.norm(ax)
        Q = X[m] - piv; al = Q @ ax; Q2 = Q + (ls - 1) * al[:, None] * ax[None]            # stretch along the ear axis
        perp = Q2 - (Q2 @ ax)[:, None] * ax[None]; Q2 = Q2 + (ts - 1) * perp                 # thickness
        R = rot([0, 0, 1], up * side) @ rot([0, 1, 0], -back * side) @ rot(ax, roll * side)
        Q3 = Q2 @ R.T + piv; ww = w[m][:, None]; Y[m] = X[m] * (1 - ww) + Q3 * ww
    return Y
M = Model(SRC, ('Material__79',), lambda X, m: WE)
pi = M.pi[0]; V0 = M.Vp[pi]
sw = M.sample_weights(); lab = np.where(sw > 0.5, 1, 2).astype(np.uint8)
TR = json.load(open('/home/user/work/trk/ear_traces.json'))
import os
if os.environ.get('EAR_FRAMES'): TR = {k: v for k, v in TR.items() if k in os.environ['EAR_FRAMES'].split(',')}
TRS = {}
for fr, v in TR.items():
    pts = []; nrm = []
    for e in v['edges']:
        e = np.array(e, float) * SC; sl = np.linalg.norm(np.diff(e, axis=0), axis=1); L = np.concatenate([[0], np.cumsum(sl)])
        s = np.arange(0, L[-1], 1.5); pts.append(np.stack([np.interp(s, L, e[:, 0]), np.interp(s, L, e[:, 1])], 1))
    TRS[fr] = (np.vstack(pts), np.array(v['tip'], float) * SC)
def render(pts, fr):
    po = T[fr]; R = np.array(po['R']); t = np.array(po['t']); fs = po['f'] * SC
    Xc = pts @ R.T + t; z = Xc[:, 2]
    u = np.round(fs * Xc[:, 0] / z + cam.W / 2 * SC).astype(np.int64); v = np.round(fs * Xc[:, 1] / z + cam.H / 2 * SC).astype(np.int64)
    ok = np.where((u >= 0) & (u < W) & (v >= 0) & (v < H) & (z > 0))[0]; idx = v[ok] * W + u[ok]; order = np.argsort(-z[ok])
    L = np.zeros(W * H, np.uint8); L[idx[order]] = lab[ok][order]; L = cv2.morphologyEx(L.reshape(H, W), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return L, R, t, fs
def cost(p, verbose=False):
    V = ear_tf(V0, WE, p); pts = M.points({pi: V}); tot = []
    for fr, (tp, tip) in TRS.items():
        L, R, t, fs = render(pts, fr); ear = (L == 1).astype(np.uint8)
        n, cc = cv2.connectedComponents(ear)
        best, bd = None, 1e9
        for c in range(1, n):
            ys, xs = np.nonzero(cc == c)
            if len(xs) < 20: continue
            d = np.mean(cKDTree(np.stack([xs, ys], 1)).query(tp)[0])
            if d < bd: best, bd = c, d
        if best is None: tot.append(80); continue
        m = (cc == best).astype(np.uint8); ext = m & cv2.dilate((L == 0).astype(np.uint8), np.ones((3, 3), np.uint8))
        ys, xs = np.nonzero(ext)
        if len(xs) < 5: tot.append(80); continue
        px = np.stack([xs, ys], 1).astype(float)
        d1 = cKDTree(px).query(tp)[0]; d2 = cKDTree(tp).query(px)[0]
        # model tip: ear pixel farthest from the projected ear pivot
        sgn = 1 if np.mean(xs) > 0 else 1
        piv2 = []
        for s_ in (1, -1):
            uv, _ = cam.proj((PIV * np.array([s_, 1, 1]))[None], R, t, fs, cam.W / 2 * SC, cam.H / 2 * SC); piv2.append(uv[0])
        ys2, xs2 = np.nonzero(m); cen = np.array([xs2.mean(), ys2.mean()]); b = min(piv2, key=lambda q: np.linalg.norm(q - cen))
        k = np.argmax(np.hypot(xs2 - b[0], ys2 - b[1])); dtip = np.hypot(xs2[k] - tip[0], ys2[k] - tip[1])
        c = np.mean(np.minimum(d1, 40)) + np.mean(np.minimum(d2, 40)) + 0.5 * min(dtip, 60); tot.append(c)
        if verbose: print(f'   frame {fr}: trace->model {np.mean(d1):.1f}  model->trace {np.mean(d2):.1f}  tip {dtip:.1f} (half-res px)')
    return float(np.mean(tot))
if __name__ == '__main__':
    p0 = np.array([0, 0, 0, 1, 1.]); print('start %.2f' % cost(p0, True), flush=True); best = None
    BND = np.array([[-12, 12], [-12, 12], [-25, 25], [0.45, 1.3], [0.3, 1.2]])
    def cb(p): return cost(np.clip(p, BND[:, 0], BND[:, 1]))
    for st in ([0, 0, 0, 1, 1], [0, 0, 0, 0.85, 0.6], [5, 0, 10, 0.8, 0.5], [-5, 5, -10, 0.9, 0.45]):
        r = minimize(cb, np.array(st, float), method='Powell', options={'xtol': 0.2, 'ftol': 0.02, 'maxfev': 220}); r.x = np.clip(r.x, BND[:, 0], BND[:, 1])
        print('from', st, '->', np.round(r.x, 2).tolist(), round(r.fun, 2), flush=True)
        if best is None or r.fun < best.fun: best = r
    print('BEST', np.round(best.x, 3).tolist(), round(best.fun, 2)); cost(best.x, True)
    json.dump({'p': best.x.tolist(), 'cost': best.fun}, open('/home/user/work/trk/ear_fit2.json', 'w'))
    V = ear_tf(V0, WE, best.x)
    from pdeform import write_new
    write_new(SRC, sys.argv[2], {pi: V})
