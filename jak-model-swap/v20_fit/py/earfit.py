import numpy as np, json, sys, cv2
sys.path.insert(0, '/home/user/work/py')
import cam, partscore as ps
from partfit import ear_tf, ear_weight
from scipy.optimize import minimize
TR = json.load(open('/home/user/work/trk/ear_traces.json'))
ps._init(sys.argv[1]); rest = ps._G['pts']; part = ps._G['part']
sel = np.where(ear_weight(rest) > 0)[0]
def resample(poly, step=4.0):
    poly = np.array(poly, float); seg = np.linalg.norm(np.diff(poly, axis=0), axis=1); L = np.concatenate([[0], np.cumsum(seg)])
    s = np.arange(0, L[-1], step); return np.stack([np.interp(s, L, poly[:, 0]), np.interp(s, L, poly[:, 1])], 1)
TRS = {fr: (np.vstack([resample(e) for e in v['edges']]), np.array(v['tip'], float)) for fr, v in TR.items()}
def ear_outline(pts, fr):
    po = ps.T[fr]; R = np.array(po['R']); t = np.array(po['t']); f = po['f']        # full resolution
    W, H = 2172, 1744; Xc = pts @ R.T + t; z = Xc[:, 2]
    u = np.round(f * Xc[:, 0] / z + W / 2).astype(np.int64); v = np.round(f * Xc[:, 1] / z + H / 2).astype(np.int64)
    ok = np.where((u >= 0) & (u < W) & (v >= 0) & (v < H) & (z > 0))[0]; idx = v[ok] * W + u[ok]; order = np.argsort(-z[ok])
    L = np.zeros(W * H, np.uint8); L[idx[order]] = (part[ok][order] == ps._G['pid']['ears']).astype(np.uint8) + 1
    L = L.reshape(H, W); ear = cv2.morphologyEx((L == 2).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return ear
from partfit import EAR_BASE
def labels_full(pts, fr):
    po = ps.T[fr]; R = np.array(po['R']); t = np.array(po['t']); f = po['f']
    W, H = 2172, 1744; Xc = pts @ R.T + t; z = Xc[:, 2]
    u = np.round(f * Xc[:, 0] / z + W / 2).astype(np.int64); v = np.round(f * Xc[:, 1] / z + H / 2).astype(np.int64)
    ok = np.where((u >= 0) & (u < W) & (v >= 0) & (v < H) & (z > 0))[0]; idx = v[ok] * W + u[ok]; order = np.argsort(-z[ok])
    L = np.zeros(W * H, np.uint8); L[idx[order]] = np.where(part[ok][order] == ps._G['pid']['ears'], 2, 1)
    L = cv2.morphologyEx(L.reshape(H, W), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); return L, R, t, f
TRDT = {}
def cost(p, verbose=False):
    pts = rest.copy(); pts[sel] = ear_tf(rest[sel], p); tot = []
    for fr, (tp, tip) in TRS.items():
        L, R, t, f = labels_full(pts, fr); ear = (L == 2).astype(np.uint8)
        if fr not in TRDT:
            canvas = np.ones(L.shape, np.uint8) * 255
            for e in TR[fr]['edges']: cv2.polylines(canvas, [np.array(e, np.int32)], False, 0, 1)
            TRDT[fr] = cv2.distanceTransform(canvas, cv2.DIST_L2, 5)
        n, cc = cv2.connectedComponents(ear)
        if n < 2: tot.append(150); continue
        near = cc[np.clip(np.round(tp[:, 1]).astype(int), 0, L.shape[0] - 1), np.clip(np.round(tp[:, 0]).astype(int), 0, L.shape[1] - 1)]
        # pick the component closest to the traces
        best_c, best_d = 1, 1e9
        for c in range(1, n):
            ys, xs = np.nonzero(cc == c)
            if len(xs) < 30: continue
            d = np.mean(np.min(np.hypot(xs[::7, None] - tp[None, :, 0], ys[::7, None] - tp[None, :, 1]), 0))
            if d < best_d: best_c, best_d = c, d
        m = (cc == best_c).astype(np.uint8)
        edge = m - cv2.erode(m, np.ones((3, 3), np.uint8))
        bg = cv2.dilate((L == 0).astype(np.uint8), np.ones((3, 3), np.uint8))
        ext = edge & bg                                               # ear edge against the background
        dt = cv2.distanceTransform((1 - edge).astype(np.uint8), cv2.DIST_L2, 5)
        ui = np.clip(np.round(tp).astype(int), 0, [L.shape[1] - 1, L.shape[0] - 1]); d1 = dt[ui[:, 1], ui[:, 0]]
        ys, xs = np.nonzero(ext); d2 = TRDT[fr][ys, xs] if len(xs) else np.array([100.0])
        side = 1 if np.mean(pts[sel][:, 0]) > 0 else 1
        bpos = []
        for sgn in (1, -1):
            uv, _ = cam.proj((EAR_BASE * np.array([sgn, 1, 1]))[None], R, t, f); bpos.append(uv[0])
        ys2, xs2 = np.nonzero(m); cen = np.array([xs2.mean(), ys2.mean()])
        b = min(bpos, key=lambda q: np.linalg.norm(q - cen))
        k = np.argmax(np.hypot(xs2 - b[0], ys2 - b[1])); mtip = np.array([xs2[k], ys2[k]])
        dtip = np.linalg.norm(mtip - tip)
        c = np.mean(np.minimum(d1, 80)) + np.mean(np.minimum(d2, 80)) + 0.5 * min(dtip, 150)
        tot.append(c)
        if verbose: print(f'   frame {fr}: trace->model {np.mean(d1):.1f}px  model->trace {np.mean(d2):.1f}px  tip {dtip:.1f}px')
    return float(np.mean(tot))
if __name__ == '__main__':
    p0 = np.array([0., 0., 0., 1., 1.]); print('start', cost(p0, True))
    best = None
    for st in ([0, 0, 0, 1, 1], [15, 20, 0, 1.0, 0.8], [-10, 30, 0, 1.0, 0.8], [10, 40, 0, 0.9, 0.7], [25, 10, 0, 0.9, 0.9]):
        r = minimize(cost, np.array(st, float), method='Powell', options={'xtol': 0.5, 'ftol': 0.05, 'maxfev': 400})
        print('from', st, '->', np.round(r.x, 2).tolist(), round(r.fun, 2), flush=True)
        if best is None or r.fun < best.fun: best = r
    print('BEST', np.round(best.x, 3).tolist(), best.fun); cost(best.x, True)
    json.dump({'p': best.x.tolist(), 'cost': best.fun}, open('/home/user/work/trk/ear_fit.json', 'w'))
