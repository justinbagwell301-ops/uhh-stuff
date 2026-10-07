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
from verify import video_bins
T = json.load(open('/home/user/work/trk/track_final.json'))
J, BIN, P = glb.prims('/home/user/work/v18.glb'); head = Head(P)
eyes = np.vstack([d['POSITION'] for d in P if d['mat'] in ('Material__74', 'Material__75')]); w = weights8(head.V, eyes, (2.02, 2.20))
S = Scene(P, head); smp = Samples(S, head, w); wfit = np.where(lipzone(smp.rest), 0, smp.w)
V = np.load(sys.argv[2]); out = sys.argv[1]; frames = sys.argv[3].split(',')
tiles = []
for fr in frames:
    p = T[fr]; R = np.array(p['R']); t = np.array(p['t']); f = p['f']
    DT = video_bins(fr); pts, _ = S.points(V); nrm = sample_normals(S, head, V, len(pts))
    M, bf = maps(pts, nrm, smp, wfit, R, t, f)
    ys, xs = np.nonzero(M['sil']); pid = bf[ys, xs]
    n2 = (nrm[pid] @ R.T)[:, :2]; b = np.round((np.degrees(np.arctan2(n2[:, 1], n2[:, 0])) % 180) / 45).astype(int) % 4
    d = DT[b, ys, xs]
    v = cv2.resize(cv2.imread(f'/home/user/work/fr/f_{int(fr):03d}.png'), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    o = (v * 0.75).astype(np.uint8)
    for y, x, dd in zip(ys, xs, d):
        o[y, x] = (0, 255, 0) if dd <= 2 else ((0, 255, 255) if dd <= 5 else (0, 0, 255))
    # where on the head are the bad points (rest position)
    rp = smp.rest[pid]; bad = d > 5
    if bad.any(): print(fr, 'bad pts', bad.sum(), '/', len(d), ' at y', np.percentile(rp[bad, 1], [10, 50, 90]).round(3), '|x|', np.percentile(np.abs(rp[bad, 0]), [10, 50, 90]).round(3), 'z', np.percentile(rp[bad, 2], [10, 50, 90]).round(3))
    cx, cy = np.median(xs).astype(int), np.median(ys).astype(int)
    tl = cv2.resize(o[cy - 90:cy + 90, cx - 90:cx + 90], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    cv2.putText(tl, f'{fr} mean {np.mean(np.minimum(d, 8)):.1f}', (5, 20), 0, 0.6, (255, 255, 255), 2); tiles.append(tl)
while len(tiles) % 3: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))
