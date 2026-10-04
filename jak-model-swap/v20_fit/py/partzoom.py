import numpy as np, json, sys, cv2
sys.path.insert(0, '/home/user/work/py')
import cam, partscore as ps
ps._init(sys.argv[1]); out = sys.argv[2]; frames = sys.argv[3].split(','); show = sys.argv[4].split(','); anchor = [float(x) for x in sys.argv[5].split(',')]; S = int(sys.argv[6])
cols = [(255, 0, 255), (0, 255, 0), (0, 255, 255), (255, 255, 0)]
tiles = []
for fr in frames:
    po = ps.T[fr]; R = np.array(po['R']); t = np.array(po['t']); f = po['f']; W, H = 2172, 1744
    pts = ps._G['pts']; part = ps._G['part']; Xc = pts @ R.T + t; z = Xc[:, 2]
    u = np.round(f * Xc[:, 0] / z + W / 2).astype(np.int64); v = np.round(f * Xc[:, 1] / z + H / 2).astype(np.int64)
    ok = np.where((u >= 0) & (u < W) & (v >= 0) & (v < H) & (z > 0))[0]; idx = v[ok] * W + u[ok]; order = np.argsort(-z[ok])
    L = np.zeros(W * H, np.int32); L[idx[order]] = part[ok][order]; L = cv2.morphologyEx(L.reshape(H, W).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    im = cv2.imread(f'/home/user/work/fr/f_{int(fr):03d}.png')
    for k, c in zip(show, cols):
        m = (L == ps._G['pid'][k]).astype(np.uint8); cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(im, [q for q in cs if cv2.contourArea(q) > 30], -1, c, 1)
    uv, _ = cam.proj(np.array([anchor]), R, t, f); cx, cy = uv[0].astype(int)
    tl = cv2.resize(im[cy - S // 2:cy + S // 2, cx - S:cx + S], (2 * 400, 400)); cv2.putText(tl, fr, (5, 20), 0, 0.6, (255, 255, 255), 2); tiles.append(tl)
cv2.imwrite(out, np.vstack(tiles))
