import numpy as np, json, sys, cv2, glb
sys.path.insert(0, '/home/user/work/py')
import cam
from headmesh import Head
from scene import Scene
T = json.load(open('/home/user/work/trk/track_final.json'))
SC = 0.5
def prim_zbuf(S, V, R, t, f, W=1086, H=872):
    pts, _ = S.points(V); lab = np.concatenate([np.full(len(g['ti']), g['i'] + 1, np.int32) for g in S.groups])
    Xc = pts @ R.T + t; z = Xc[:, 2]; fs = f * SC
    u = np.round(fs * Xc[:, 0] / z + cam.W / 2 * SC).astype(np.int64); v = np.round(fs * Xc[:, 1] / z + cam.H / 2 * SC).astype(np.int64)
    ok = np.where((u >= 0) & (u < W) & (v >= 0) & (v < H) & (z > 0))[0]; idx = v[ok] * W + u[ok]; order = np.argsort(-z[ok])
    L = np.zeros(W * H, np.int32); L[idx[order]] = lab[ok][order]; L = L.reshape(H, W)
    return cv2.morphologyEx(L.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(np.int32)
def blue_mask(fr):
    v = cv2.resize(cv2.imread(f'/home/user/work/fr/f_{int(fr):03d}.png'), None, fx=SC, fy=SC, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(v, cv2.COLOR_BGR2HSV)
    m = (hsv[..., 0] > 95) & (hsv[..., 0] < 130) & (hsv[..., 1] > 110) & (hsv[..., 2] > 40)
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0, v
if __name__ == '__main__':
    J, BIN, P = glb.prims(sys.argv[1]); head = Head(P); S = Scene(P, head)
    names = [d['mat'] for d in P]; tiles = []
    for fr in sys.argv[3].split(','):
        p = T[fr]; R = np.array(p['R']); t = np.array(p['t'])
        L = prim_zbuf(S, head.V, R, t, p['f']); bm, v = blue_mask(fr)
        o = (v * 0.5).astype(np.uint8); o[bm] = (255, 120, 0)
        cols = {'Material__50': (0, 0, 255), 'Material__51': (0, 255, 255), 'Material__79': (0, 255, 0), 'Material__64': (255, 0, 255), 'Material__69': (255, 255, 255)}
        for mname, col in cols.items():
            k = names.index(mname) + 1; m = (L == k).astype(np.uint8); e = m - cv2.erode(m, np.ones((3, 3), np.uint8)); o[e > 0] = col
        uv, _ = cam.proj(np.array([[0, 2.3, 0.1]]), R, t, p['f'] * SC, cam.W / 4, cam.H / 4); cx, cy = uv[0].astype(int)
        tl = cv2.resize(o[cy - 110:cy + 130, cx - 120:cx + 120], None, fx=1.6, fy=1.6, interpolation=cv2.INTER_NEAREST)
        cv2.putText(tl, fr, (5, 20), 0, 0.6, (255, 255, 255), 2); tiles.append(tl)
    while len(tiles) % 3: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(sys.argv[2], np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))
