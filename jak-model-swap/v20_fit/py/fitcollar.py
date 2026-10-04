import numpy as np, json, sys, cv2, glb, os
sys.path.insert(0, '/home/user/work/py')
import cam
from multiprocessing import Pool
T = json.load(open('/home/user/work/trk/track_final.json'))
SC = 0.5; W, H = 1086, 872
BLUE = ('Material__50', 'Material__51'); SKIN = ('Material__79',)
def deform_collar(X, p, base=2.10, top=2.37):
    """p = (front height factor, V opening (sideways push at the front), front start z, unused)."""
    kf, op, zf, _ = p
    s = np.clip((X[:, 1] - base) / (top - base), 0, 1)
    fr = np.clip((X[:, 2] - zf) / 0.12, 0, 1)                       # 0 at the back, 1 at the front
    cen = np.exp(-(X[:, 0] / 0.22) ** 2)                            # strongest near the centre line
    k = 1 - (1 - kf) * fr * cen
    Y = X.copy()
    Y[:, 1] = np.where(X[:, 1] > base, base + (X[:, 1] - base) * k, X[:, 1])
    Y[:, 0] = X[:, 0] + op * np.sign(X[:, 0]) * fr * s * cen
    return Y
_G = {}
def _init(glbpath):
    from headmesh import Head
    from scene import Scene
    J, B, P = glb.prims(glbpath); head = Head(P); S = Scene(P, head)
    names = [d['mat'] for d in P]
    cls = np.zeros(len(P) + 1, np.uint8)
    for i, n in enumerate(names):
        cls[i + 1] = 1 if n in BLUE else (2 if n in SKIN else 3)
    _G.update(S=S, head=head, names=names, cls=cls, vid={})
def points(p):
    S = _G['S']; out = []; lab = []
    for g in S.groups:
        X = g['X']
        if _G['names'][g['i']] in BLUE: X = deform_collar(X, p)
        I = g['I']; A, B_, C = X[I[g['ti'], 0]], X[I[g['ti'], 1]], X[I[g['ti'], 2]]
        out.append(A + g['u'][:, None] * (B_ - A) + g['v'][:, None] * (C - A)); lab.append(np.full(len(g['ti']), _G['cls'][g['i'] + 1], np.uint8))
    return np.vstack(out), np.concatenate(lab)
def video_masks(fr):
    if fr not in _G['vid']:
        v = cv2.resize(cv2.imread(f'/home/user/work/fr/f_{int(fr):03d}.png'), None, fx=SC, fy=SC, interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(v, cv2.COLOR_BGR2HSV); h, s, vv = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
        blue = (h > 95) & (h < 130) & (s > 110) & (vv > 40)
        skin = (h >= 3) & (h <= 22) & (s > 70) & (s < 210) & (vv > 120)
        _G['vid'][fr] = (blue, skin)
    return _G['vid'][fr]
def frame_cost(args):
    fr, p = args
    pts, lab = points(p); po = T[fr]; R = np.array(po['R']); t = np.array(po['t']); fs = po['f'] * SC
    Xc = pts @ R.T + t; z = Xc[:, 2]
    u = np.round(fs * Xc[:, 0] / z + cam.W / 2 * SC).astype(np.int64); v = np.round(fs * Xc[:, 1] / z + cam.H / 2 * SC).astype(np.int64)
    ok = np.where((u >= 0) & (u < W) & (v >= 0) & (v < H) & (z > 0))[0]; idx = v[ok] * W + u[ok]; order = np.argsort(-z[ok])
    L = np.zeros(W * H, np.uint8); L[idx[order]] = lab[ok][order]; L = L.reshape(H, W)
    L = cv2.morphologyEx(L, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    # ROI: neck band from mouth level down to the chest
    roi_pts = np.array([[x, y, z] for x in (-0.45, 0.45) for y in (1.95, 2.33) for z in (-0.3, 0.35)])
    uv, _ = cam.proj(roi_pts, R, t, fs, cam.W / 2 * SC, cam.H / 2 * SC)
    x0, y0 = np.clip(uv.min(0).astype(int), 0, [W - 1, H - 1]); x1, y1 = np.clip(uv.max(0).astype(int), 0, [W - 1, H - 1])
    blue, skin = video_masks(fr)
    Lr = L[y0:y1, x0:x1]; valid = Lr != 3                     # ignore pixels the model's arms/straps/hair cover
    mb = Lr == 1; ms = Lr == 2; vb = blue[y0:y1, x0:x1]; vs = skin[y0:y1, x0:x1]
    area = max(1, valid.sum())
    return fr, (np.sum((mb ^ vb) & valid) + np.sum((ms ^ vs) & valid)) / area
class Cost:
    def __init__(self, glbpath, frames, n=4):
        self.frames = frames; self.pool = Pool(n, initializer=_init, initargs=(glbpath,))
    def __call__(self, p):
        r = dict(self.pool.map(frame_cost, [(f, tuple(p)) for f in self.frames]))
        return float(np.mean(list(r.values()))), r
if __name__ == '__main__':
    ks = sorted(T, key=int); frames = ks[::3]
    C = Cost('/home/user/work/v21a.glb', frames)
    p = np.array([1.0, 0.0, 0.05, 0.0]); cache = {}
    def ev(q):
        key = tuple(np.round(q, 4))
        if key not in cache: cache[key] = C(q)[0]; print('p', key, 'cost %.4f' % cache[key], flush=True)
        return cache[key]
    best = ev(p); steps = np.array([0.15, 0.02, 0.04, 0.0]); lo = np.array([0.0, -0.02, -0.1, 0]); hi = np.array([1.2, 0.12, 0.2, 0])
    for rnd in range(3):
        for i in range(3):
            for d in (1, -1):
                while True:
                    q = p.copy(); q[i] += d * steps[i]
                    if not (lo[i] <= q[i] <= hi[i]): break
                    c = ev(q)
                    if c < best - 1e-4: p, best = q, c
                    else: break
        steps /= 2
    print('BEST', p.tolist(), best); json.dump({'p': p.tolist(), 'cost': best, 'frames': frames}, open('/home/user/work/trk/collar_fit2.json', 'w'))
