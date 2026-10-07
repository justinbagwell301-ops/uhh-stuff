import numpy as np, json, sys, cv2, glb, os
sys.path.insert(0, '/home/user/work/py')
import cam
from multiprocessing import Pool
T = json.load(open('/home/user/work/trk/track_final.json')); SC = 0.5; W, H = 1086, 872
PARTS = {'hair': ('Material__0', 'Material__1'), 'goggles': ('Material__55', 'Material__56', 'Material__57'), 'eyes': ('Material__74', 'Material__75'),
         'brows': ('Material__76',), 'headband/straps': ('Material__64', 'Material__72'), 'collar': ('Material__50', 'Material__51'), 'earrings': ('Material__77',)}
_G = {}
def _init(path):
    from headmesh import Head
    from scene import Scene
    J, B, P = glb.prims(path); head = Head(P); S = Scene(P, head)
    names = [d['mat'] for d in P]; pts, _ = S.points()
    lab = np.concatenate([np.full(len(g['ti']), g['i'] + 1, np.int32) for g in S.groups])
    # split head skin into face / ears / neck by rest position
    part = np.zeros(len(pts), np.int32); pid = {n: i + 1 for i, n in enumerate(['face', 'ears', 'neck'] + list(PARTS))}
    for k, mats in PARTS.items():
        ids = [i + 1 for i, n in enumerate(names) if n in mats]; part[np.isin(lab, ids)] = pid[k]
    hs = lab == names.index('Material__79') + 1
    part[hs & (np.abs(pts[:, 0]) > 0.24) & (pts[:, 1] > 2.35)] = pid['ears']
    part[hs & (np.abs(pts[:, 0]) <= 0.24) & (pts[:, 1] > 2.2)] = pid['face']
    part[hs & (pts[:, 1] <= 2.2) & (pts[:, 1] > 1.95)] = pid['neck']
    part[part == 0] = 99
    _G.update(pts=pts, part=part, pid=pid)
def oriented_dt(fr, nb=4):
    v = cv2.resize(cv2.imread(f'/home/user/work/fr/f_{int(fr):03d}.png'), None, fx=SC, fy=SC, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(cv2.cvtColor(v, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    e = cv2.Canny(g, 25, 70) > 0
    gx = cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 1, 0); gy = cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 0, 1)
    ang = np.degrees(np.arctan2(gy, gx)) % 180; out = []
    for b in range(nb):
        d = np.abs((ang - b * 180 / nb + 90) % 180 - 90); m = e & (d <= 180 / nb * 0.75)
        out.append(cv2.distanceTransform((~m).astype(np.uint8) * 255, cv2.DIST_L2, 5))
    return np.stack(out)
def frame(fr):
    po = T[fr]; R = np.array(po['R']); t = np.array(po['t']); fs = po['f'] * SC
    pts = _G['pts']; part = _G['part']
    Xc = pts @ R.T + t; z = Xc[:, 2]
    u = np.round(fs * Xc[:, 0] / z + cam.W / 2 * SC).astype(np.int64); v = np.round(fs * Xc[:, 1] / z + cam.H / 2 * SC).astype(np.int64)
    ok = np.where((u >= 0) & (u < W) & (v >= 0) & (v < H) & (z > 0))[0]; idx = v[ok] * W + u[ok]; order = np.argsort(-z[ok])
    L = np.zeros(W * H, np.int32); L[idx[order]] = part[ok][order]; L = L.reshape(H, W)
    L = cv2.morphologyEx(L.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(np.int32)
    gy, gx = np.gradient(L.astype(np.float32))
    edge = (np.abs(gx) + np.abs(gy)) > 0
    # boundary pixels belong to the nearer-to-camera part on either side: take the part at the pixel
    ys, xs = np.nonzero(edge & (L != 99) & (L != 0))
    nx = gx[ys, xs]; ny = gy[ys, xs]; ang = np.degrees(np.arctan2(ny, nx)) % 180; b = np.round(ang / 45).astype(int) % 4
    DT = oriented_dt(fr); d = DT[b, ys, xs]; lab = L[ys, xs]
    res = {}
    for k, i in _G['pid'].items():
        m = lab == i
        if m.sum() > 20: res[k] = (float(np.mean(np.minimum(d[m], 8))), int(m.sum()))
    return fr, res
if __name__ == '__main__':
    path = sys.argv[1]; pool = Pool(4, initializer=_init, initargs=(path,))
    R = dict(pool.map(frame, sorted(T, key=int)))
    json.dump(R, open(sys.argv[2], 'w'))
    keys = sorted({k for r in R.values() for k in r})
    for k in keys:
        vals = [r[k][0] for r in R.values() if k in r]
        print(f'{k:16s} frames {len(vals):3d}  mean edge distance {np.mean(vals):.2f} px (half res)')
