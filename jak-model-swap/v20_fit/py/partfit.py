import numpy as np, json, sys, glb, os
sys.path.insert(0, '/home/user/work/py')
from multiprocessing import Pool
import partscore as ps
def ss(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def rotm(ax, ay, az):
    cx, sx, cy, sy, cz, sz = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay), np.cos(az), np.sin(az)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]); Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]); Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx
EAR_BASE = np.array([0.20, 2.60, 0.05])
def ear_weight(X):
    return ss(np.abs(X[:, 0]), 0.20, 0.30) * ss(X[:, 1], 2.30, 2.42)
def ear_tf(X, p, w=None):
    """p = (tilt up deg, sweep back deg, roll deg, length scale, thickness scale); mirrored for the left/right ear."""
    up, back, roll, ls, ts = p
    if w is None: w = ear_weight(X)
    Y = X.copy(); s = np.sign(X[:, 0])
    for side in (1, -1):
        m = (s == side) & (w > 0)
        if not m.any(): continue
        b = EAR_BASE * np.array([side, 1, 1]); Q = X[m] - b
        # local frame: e1 = outward (x), scale along e1 by ls, thickness (y,z) by ts
        Q2 = Q * np.array([ls, ts, ts])
        R = rotm(np.radians(roll) * side, np.radians(-back) * side, np.radians(up) * side)
        Qr = Q2 @ R.T + b; ww = w[m][:, None]
        Y[m] = X[m] * (1 - ww) + Qr * ww
    return Y
HAIR_BASE = 2.62
HAIR_PIVOT = np.array([0.0, 2.64, -0.02])
def hair_tf(X, p):
    """p = (height scale, sweep back per unit height, width scale, forward/back shift[, tilt back deg, depth scale])."""
    sy, kz, sx, dz = p[:4]; tilt = p[4] if len(p) > 4 else 0.0; sd = p[5] if len(p) > 5 else 1.0
    if tilt != 0.0 or sd != 1.0:
        w = ss(X[:, 1], 2.56, 2.70)[:, None]
        a = np.radians(tilt); R = np.array([[1, 0, 0], [0, np.cos(a), np.sin(a)], [0, -np.sin(a), np.cos(a)]])
        Q = (X - HAIR_PIVOT) * np.array([1, 1, sd]); Q = Q @ R.T + HAIR_PIVOT
        X = X * (1 - w) + Q * w
    Y = X.copy(); h = np.maximum(X[:, 1] - HAIR_BASE, 0)
    Y[:, 1] = np.where(X[:, 1] > HAIR_BASE, HAIR_BASE + h * sy, X[:, 1])
    Y[:, 2] = X[:, 2] - kz * h + dz * ss(X[:, 1], 2.55, 2.75)
    Y[:, 0] = X[:, 0] * (1 + (sx - 1) * ss(X[:, 1], 2.55, 2.75))
    return Y
_W = {}
def _init(path, which):
    ps._init(path); pts = ps._G['pts']; part = ps._G['part']; pid = ps._G['pid']
    _W['rest'] = pts.copy(); _W['which'] = which
    if which == 'ears':
        _W['sel'] = np.where(ear_weight(pts) > 0)[0]
    else:
        _W['sel'] = np.where(part == pid['hair'])[0]
def _frame(args):
    fr, p = args; pts = _W['rest'].copy(); s = _W['sel']
    pts[s] = ear_tf(pts[s], p) if _W['which'] == 'ears' else hair_tf(pts[s], p)
    ps._G['pts'] = pts; _, r = ps.frame(fr)
    k = _W['which']; return r.get(k, (8.0, 0))[0]
class Obj:
    def __init__(self, path, which, frames):
        self.frames = frames; self.pool = Pool(4, initializer=_init, initargs=(path, which))
    def __call__(self, p): return float(np.mean(self.pool.map(_frame, [(f, tuple(p)) for f in self.frames])))
def descend(obj, p, steps, lo, hi, rounds=3, tag=''):
    cache = {}
    def ev(q):
        key = tuple(np.round(q, 4))
        if key not in cache: cache[key] = obj(q); print(tag, 'p', key, '%.3f' % cache[key], flush=True)
        return cache[key]
    best = ev(p); steps = np.array(steps, float)
    for r in range(rounds):
        for i in range(len(p)):
            for d in (1, -1):
                while True:
                    q = p.copy(); q[i] += d * steps[i]
                    if not (lo[i] <= q[i] <= hi[i]): break
                    c = ev(q)
                    if c < best - 1e-3: p, best = q, c
                    else: break
        steps /= 2
    return p, best
if __name__ == '__main__':
    which = sys.argv[2]; path = sys.argv[1]
    frames = sorted(ps.T, key=int)[::2]
    obj = Obj(path, which, frames)
    if which == 'ears':
        p, b = descend(obj, np.array([0., 0., 0., 1., 1.]), [8, 8, 8, 0.1, 0.15], [-40, -40, -40, 0.6, 0.4], [40, 60, 40, 1.4, 1.5], tag='ears')
    else:
        p, b = descend(obj, np.array([1., 0., 1., 0.]), [0.1, 0.15, 0.08, 0.03], [0.5, -0.6, 0.7, -0.15], [1.3, 0.8, 1.3, 0.15], tag='hair')
    print('BEST', which, p.tolist(), b); json.dump({'p': p.tolist(), 'cost': b}, open(f'/home/user/work/trk/fit_{which}.json', 'w'))
