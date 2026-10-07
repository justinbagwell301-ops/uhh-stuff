import numpy as np, json, sys, cv2, glb, os
sys.path.insert(0, '/home/user/work/py')
os.environ.setdefault('EYE_LO', '0.02'); os.environ.setdefault('EYE_HI', '0.07')
import cam
from headmesh import Head
from scene import Scene
from fit4 import Samples
from fit5 import lipzone
from fit6 import sample_normals
from fit7 import maps
from fit8 import weights8
T = json.load(open('/home/user/work/trk/track_final.json'))
J, BIN, P = glb.prims('/home/user/work/v18.glb'); head = Head(P)
eyes = np.vstack([d['POSITION'] for d in P if d['mat'] in ('Material__74', 'Material__75')]); w = weights8(head.V, eyes, (2.02, 2.20))
S = Scene(P, head); smp = Samples(S, head, w); wfit = np.where(lipzone(smp.rest), 0, smp.w)
def edges(fr):
    v = cv2.resize(cv2.imread(f'/home/user/work/fr/f_{int(fr):03d}.png'), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(cv2.cvtColor(v, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    e = cv2.Canny(g.astype(np.uint8), 30, 80) > 0
    return v, e, gx, gy
def signed(fr, V, smax=16):
    p = T[fr]; R = np.array(p['R']); t = np.array(p['t'])
    pts, _ = S.points(V); nrm = sample_normals(S, head, V, len(pts))
    M, bf = maps(pts, nrm, smp, wfit, R, t, p['f']); ys, xs = np.nonzero(M['sil']); pid = bf[ys, xs]
    n2 = (nrm[pid] @ R.T)[:, :2]; n2 /= np.linalg.norm(n2, axis=1, keepdims=True) + 1e-9
    v, e, gx, gy = edges(fr); H, W = e.shape; out = np.full(len(xs), np.nan)
    steps = np.arange(-smax, smax + 0.5, 0.5); steps = steps[np.argsort(np.abs(steps))]
    for i, (x, y, n) in enumerate(zip(xs, ys, n2)):
        for s in steps:
            qx, qy = int(round(x + s * n[0])), int(round(y + s * n[1]))
            if 0 <= qx < W and 0 <= qy < H and e[qy, qx]:
                gg = np.array([gx[qy, qx], gy[qy, qx]]); gn = np.linalg.norm(gg)
                if gn > 0 and abs(gg @ n) / gn > 0.7: out[i] = s; break
    return xs, ys, n2, out, pid, v
if __name__ == '__main__':
    V = np.load(sys.argv[2]); tiles = []
    for fr in sys.argv[3].split(','):
        xs, ys, n2, s, pid, v = signed(fr, V); o = (v * 0.7).astype(np.uint8)
        for x, y, n, d in zip(xs, ys, n2, s):
            if np.isnan(d): o[y, x] = (0, 0, 255); continue
            col = (255, 0, 255) if d > 1.5 else ((0, 160, 255) if d < -1.5 else (0, 255, 0))
            cv2.line(o, (x, y), (int(x + n[0] * d), int(y + n[1] * d)), col, 1)
        rp = smp.rest[pid]; ok = ~np.isnan(s)
        for nm, m in (('cheek y>2.30', rp[:, 1] > 2.30), ('jaw 2.20-2.30', (rp[:, 1] <= 2.30) & (rp[:, 1] > 2.20)), ('under y<2.20', rp[:, 1] <= 2.20)):
            mm = m & ok
            if mm.sum() > 5: print(fr, nm, 'n', mm.sum(), 'median signed offset %.1f px (+ = video edge further out)' % np.median(s[mm]))
        cx, cy = int(np.median(xs)), int(np.median(ys))
        tl = cv2.resize(o[cy - 90:cy + 90, cx - 90:cx + 90], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        cv2.putText(tl, fr, (5, 20), 0, 0.6, (255, 255, 255), 2); tiles.append(tl)
    while len(tiles) % 3: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(sys.argv[1], np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))
