import numpy as np, json, sys, cv2
sys.path.insert(0, '/home/user/work/py')
import cam, partscore as ps
from partfit import hair_tf
from scipy.optimize import minimize
TR = json.load(open('/home/user/work/trk/hair_traces.json'))
ps._init(sys.argv[1]); rest = ps._G['pts']; part = ps._G['part']; hid = ps._G['pid']['hair']
sel = np.where(part == hid)[0]
TRDT = {}; BOX = {}
def labels(pts, fr):
    po = ps.T[fr]; R = np.array(po['R']); t = np.array(po['t']); f = po['f']; W, H = 2172, 1744
    Xc = pts @ R.T + t; z = Xc[:, 2]
    u = np.round(f * Xc[:, 0] / z + W / 2).astype(np.int64); v = np.round(f * Xc[:, 1] / z + H / 2).astype(np.int64)
    ok = np.where((u >= 0) & (u < W) & (v >= 0) & (v < H) & (z > 0))[0]; idx = v[ok] * W + u[ok]; order = np.argsort(-z[ok])
    L = np.zeros(W * H, np.uint8); L[idx[order]] = np.where(part[ok][order] == hid, 2, 1)
    return cv2.morphologyEx(L.reshape(H, W), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
def cost(p, verbose=False):
    pts = rest.copy(); pts[sel] = hair_tf(rest[sel], p); tot = []
    for fr, polys in TR.items():
        L = labels(pts, fr)
        if fr not in TRDT:
            cv_ = np.ones(L.shape, np.uint8) * 255
            for e in polys: cv2.polylines(cv_, [np.array(e, np.int32)], False, 0, 1)
            TRDT[fr] = cv2.distanceTransform(cv_, cv2.DIST_L2, 5)
            allp = np.vstack(polys); BOX[fr] = (allp.min(0) - 40, allp.max(0) + 40)
        hair = (L == 2).astype(np.uint8); edge = hair - cv2.erode(hair, np.ones((3, 3), np.uint8))
        ext = edge & cv2.dilate((L == 0).astype(np.uint8), np.ones((3, 3), np.uint8))
        dt = cv2.distanceTransform((1 - ext).astype(np.uint8), cv2.DIST_L2, 5)
        tp = np.vstack([np.array(e, float) for e in polys])
        seg = []
        for e in polys:
            e = np.array(e, float); sl = np.linalg.norm(np.diff(e, axis=0), axis=1); Lc = np.concatenate([[0], np.cumsum(sl)])
            s = np.arange(0, Lc[-1], 4.0); seg.append(np.stack([np.interp(s, Lc, e[:, 0]), np.interp(s, Lc, e[:, 1])], 1))
        tp = np.vstack(seg); ui = np.clip(np.round(tp).astype(int), 0, [L.shape[1] - 1, L.shape[0] - 1])
        d1 = dt[ui[:, 1], ui[:, 0]]
        (x0, y0), (x1, y1) = BOX[fr]; ys, xs = np.nonzero(ext)
        m = (xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)
        d2 = TRDT[fr][ys[m], xs[m]] if m.any() else np.array([60.0])
        c = np.mean(np.minimum(d1, 60)) + np.mean(np.minimum(d2, 60)); tot.append(c)
        if verbose: print(f'   frame {fr}: trace->model {np.mean(np.minimum(d1,60)):.1f}px  model->trace {np.mean(np.minimum(d2,60)):.1f}px')
    return float(np.mean(tot))
if __name__ == '__main__':
    print('start', cost(np.array([1., 0., 1., 0., 0., 1.]), True), flush=True); best = None
    for st in ([0.92, 0.03, 0.85, -0.03, 0, 1], [0.92, 0.0, 0.85, 0, 20, 1.1], [0.95, 0.0, 0.85, 0, 35, 1.2], [1.0, 0.0, 0.85, 0, 50, 1.2]):
        r = minimize(cost, np.array(st, float), method='Powell', options={'xtol': 0.005, 'ftol': 0.02, 'maxfev': 300})
        print('from', st, '->', np.round(r.x, 3).tolist(), round(r.fun, 2), flush=True)
        if best is None or r.fun < best.fun: best = r
    print('BEST', np.round(best.x, 3).tolist(), best.fun); cost(best.x, True)
    json.dump({'p': best.x.tolist(), 'cost': best.fun}, open('/home/user/work/trk/hair_fit.json', 'w'))
