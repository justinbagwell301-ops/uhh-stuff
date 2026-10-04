import numpy as np, json, sys, cv2, subprocess
sys.path.insert(0, '/home/user/work/py')
import cam, partscore as ps
ps._init(sys.argv[1]); T = ps.T
frames = [k for k in T if 37 <= int(k) <= 54 or 98 <= int(k) <= 115][::2]
th = []
for fr in frames:
    po = T[fr]; R = np.array(po['R']); t = np.array(po['t']); f = po['f']; W, H = 2172, 1744
    pts = ps._G['pts']; part = ps._G['part']; Xc = pts @ R.T + t; z = Xc[:, 2]
    u = np.round(f * Xc[:, 0] / z + W / 2).astype(np.int64); v = np.round(f * Xc[:, 1] / z + H / 2).astype(np.int64)
    ok = np.where((u >= 0) & (u < W) & (v >= 0) & (v < H) & (z > 0))[0]; idx = v[ok] * W + u[ok]; order = np.argsort(-z[ok])
    L = np.zeros(W * H, np.uint8); L[idx[order]] = (part[ok][order] == ps._G['pid']['brows']).astype(np.uint8)
    m = cv2.morphologyEx(L.reshape(H, W), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cols = np.where(m.sum(0) > 0)[0]
    if len(cols): th.append(np.median(m[:, cols].sum(0)))
print('model brow thickness px (median over front frames):', np.median(th))
