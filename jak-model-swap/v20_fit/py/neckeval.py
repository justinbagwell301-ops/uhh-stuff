import numpy as np, json, sys, cv2, glb
sys.path.insert(0, '/home/user/work/py')
import cam
from headmesh import Head
from scene import Scene
T = json.load(open('/home/user/work/trk/track_final.json'))
TR = {'4': [[455,915],[475,925],[495,935],[510,945]], '46a': [[497,895],[500,910],[510,925],[528,935]], '46b': [[612,880],[612,898],[606,912],[600,925]]}
J, B, P = glb.prims(sys.argv[1]); head = Head(P); S = Scene(P, head)
pts, _ = S.points(); lab = np.concatenate([np.full(len(g['ti']), 1 if P[g['i']]['mat'] == 'Material__79' else 2, np.uint8) for g in S.groups])
tot = []
for key, poly in TR.items():
    fr = key[:2] if key.startswith('46') else key
    po = T[fr]; R = np.array(po['R']); t = np.array(po['t']); f = po['f']; W, H = 2172, 1744
    Xc = pts @ R.T + t; z = Xc[:, 2]; u = np.round(f * Xc[:, 0] / z + W / 2).astype(np.int64); v = np.round(f * Xc[:, 1] / z + H / 2).astype(np.int64)
    ok = np.where((u >= 0) & (u < W) & (v >= 0) & (v < H) & (z > 0))[0]; idx = v[ok] * W + u[ok]; order = np.argsort(-z[ok])
    L = np.zeros(W * H, np.uint8); L[idx[order]] = lab[ok][order]; L = cv2.morphologyEx(L.reshape(H, W), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    skin = (L == 1).astype(np.uint8); e = skin - cv2.erode(skin, np.ones((3, 3), np.uint8))
    dt = cv2.distanceTransform((1 - e).astype(np.uint8), cv2.DIST_L2, 5)
    q = np.array(poly, float); seg = np.linalg.norm(np.diff(q, axis=0), axis=1); Lc = np.concatenate([[0], np.cumsum(seg)])
    s = np.arange(0, Lc[-1], 2.0); qq = np.stack([np.interp(s, Lc, q[:, 0]), np.interp(s, Lc, q[:, 1])], 1).astype(int)
    d = dt[qq[:, 1], qq[:, 0]]; tot.append(np.mean(np.minimum(d, 40)))
print(' '.join(f'{k}:{v:.1f}' for k, v in zip(TR, tot)), np.mean(tot))
