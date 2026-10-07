import numpy as np, json, sys, cv2
sys.path.insert(0, '/home/user/work/py')
import partscore as ps, cam
ps._init(sys.argv[1]); out = sys.argv[2]; frames = sys.argv[3].split(','); show = sys.argv[4].split(',')
cols = {'ears': (0, 0, 255), 'hair': (0, 255, 255), 'headband/straps': (255, 0, 255), 'face': (0, 255, 0), 'neck': (255, 255, 0), 'collar': (255, 128, 0), 'goggles': (255, 255, 255), 'earrings': (0, 128, 255)}
tiles = []
for fr in frames:
    po = ps.T[fr]; R = np.array(po['R']); t = np.array(po['t']); fs = po['f'] * ps.SC
    pts = ps._G['pts']; part = ps._G['part']; Xc = pts @ R.T + t; z = Xc[:, 2]
    u = np.round(fs * Xc[:, 0] / z + cam.W / 4).astype(np.int64); v = np.round(fs * Xc[:, 1] / z + cam.H / 4).astype(np.int64)
    ok = np.where((u >= 0) & (u < 1086) & (v >= 0) & (v < 872) & (z > 0))[0]; idx = v[ok] * 1086 + u[ok]; order = np.argsort(-z[ok])
    L = np.zeros(1086 * 872, np.int32); L[idx[order]] = part[ok][order]; L = cv2.morphologyEx(L.reshape(872, 1086).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    im = cv2.resize(cv2.imread(f'/home/user/work/fr/f_{int(fr):03d}.png'), None, fx=0.5, fy=0.5)
    for k in show:
        m = (L == ps._G['pid'][k]).astype(np.uint8); cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(im, [c for c in cs if cv2.contourArea(c) > 15], -1, cols[k], 1)
    uv, _ = cam.proj(np.array([[0, 2.6, 0.0]]), R, t, fs, cam.W / 4, cam.H / 4); cx, cy = uv[0].astype(int)
    tl = cv2.resize(im[max(0, cy - 190):cy + 160, max(0, cx - 220):cx + 220], (440, 350)); cv2.putText(tl, fr, (5, 20), 0, 0.6, (255, 255, 255), 2); tiles.append(tl)
while len(tiles) % 3: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))
