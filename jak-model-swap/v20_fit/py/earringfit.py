import numpy as np, json, sys, cv2, glb
sys.path.insert(0, '/home/user/work/py')
import cam
from headmesh import Head
from scene import Scene
from scipy.optimize import least_squares
T = json.load(open('/home/user/work/trk/track_final.json'))
src = sys.argv[1]
J, B, P = glb.prims(src); head = Head(P); S = Scene(P, head)
E = [d for d in P if d['mat'] == 'Material__77'][0]['POSITION'].astype(float)
CL = E[E[:, 0] > 0].mean(0); CR = E[E[:, 0] < 0].mean(0)
pts, _ = S.points(); W, H = 2172, 1744
obs = []; dbg = []
for fr in sorted(T, key=int):
    po = T[fr]; R = np.array(po['R']); t = np.array(po['t']); f = po['f']
    Xc = pts @ R.T + t; z = Xc[:, 2]; u = np.round(f * Xc[:, 0] / z + W / 2).astype(np.int64); v = np.round(f * Xc[:, 1] / z + H / 2).astype(np.int64)
    ok = np.where((u >= 0) & (u < W) & (v >= 0) & (v < H) & (z > 0))[0]; idx = v[ok] * W + u[ok]
    D = np.full(W * H, np.inf); np.minimum.at(D, idx, z[ok]); D = D.reshape(H, W)
    img = cv2.imread(f'/home/user/work/fr/f_{int(fr):03d}.png'); hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    white = ((hsv[..., 2] > 185) & (hsv[..., 1] < 45)).astype(np.uint8)
    for side, C in (('L', CL), ('R', CR)):
        uv, zz = cam.proj(C[None], R, t, f); x, y = uv[0].astype(int)
        if not (60 <= x < W - 60 and 60 <= y < H - 60): continue
        if D[y, x] < zz[0] - 0.04: continue                       # hidden behind the head
        win = white[y - 90:y + 90, x - 110:x + 110]
        n, cc, st, cen = cv2.connectedComponentsWithStats(win)
        cands = [(np.hypot(cen[k][0] - 110, cen[k][1] - 90), k) for k in range(1, n) if 25 < st[k, cv2.CC_STAT_AREA] < 1500]
        if not cands: continue
        d, k = min(cands)
        if d > 85: continue
        obs.append((fr, side, cen[k][0] + x - 110, cen[k][1] + y - 90)); dbg.append((fr, side, x, y, d))
print('earring detections', len(obs), 'in', len({o[0] for o in obs}), 'frames')
def resid(p):
    out = []
    for fr, side, ox, oy in obs:
        po = T[fr]; R = np.array(po['R']); t = np.array(po['t']); f = po['f']
        C = (CL + p * np.array([1, 1, 1])) if side == 'L' else (CR + p * np.array([-1, 1, 1]))
        uv, _ = cam.proj(C[None], R, t, f); out += [uv[0, 0] - ox, uv[0, 1] - oy]
    return np.array(out)
r0 = resid(np.zeros(3)).reshape(-1, 2); print('before: median offset px', np.median(np.linalg.norm(r0, axis=1)).round(1))
sol = least_squares(resid, np.zeros(3), loss='soft_l1', f_scale=15)
r1 = sol.fun.reshape(-1, 2); print('shift (model units, mirrored for left/right):', sol.x.round(4), ' after: median offset px', np.median(np.linalg.norm(r1, axis=1)).round(1))
print('shift for +x earring', (sol.x).round(4), 'centre', CL.round(3), '->', (CL + sol.x).round(3))
json.dump({'shift': sol.x.tolist(), 'n': len(obs), 'before_px': float(np.median(np.linalg.norm(r0, axis=1))), 'after_px': float(np.median(np.linalg.norm(r1, axis=1)))}, open('/home/user/work/trk/earring_fit.json', 'w'))
if len(sys.argv) > 2:
    tiles = []
    for fr in sys.argv[2].split(','):
        img = cv2.imread(f'/home/user/work/fr/f_{int(fr):03d}.png'); po = T[fr]; R = np.array(po['R']); t = np.array(po['t']); f = po['f']
        for o in obs:
            if o[0] == fr: cv2.circle(img, (int(o[2]), int(o[3])), 8, (0, 255, 0), 2)
        for C, col in ((CL, (0, 0, 255)), (CR, (255, 0, 255))):
            uv, _ = cam.proj(C[None], R, t, f); cv2.circle(img, tuple(uv[0].astype(int)), 8, col, 2)
            uv2, _ = cam.proj((C + sol.x * np.array([1 if C[0] > 0 else -1, 1, 1]))[None], R, t, f); cv2.drawMarker(img, tuple(uv2[0].astype(int)), (255, 255, 0), cv2.MARKER_CROSS, 16, 2)
        uv, _ = cam.proj(np.array([[0, 2.4, 0.1]]), R, t, f); cx, cy = uv[0].astype(int)
        tiles.append(cv2.resize(img[cy - 250:cy + 250, cx - 300:cx + 300], (480, 400)))
    cv2.imwrite('/home/user/work/trk/earring_dets.jpg', np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:6])]))
