import numpy as np, json, sys, cv2, glb
sys.path.insert(0, '/home/user/work/py')
import cam
from headmesh import Head
from scene import Scene
T = json.load(open('/home/user/work/trk/track_final.json'))
SC = 0.5
def ray_plane_y(u, v, R, t, f, zplane):
    """back-project half-res pixel (u,v) onto the model plane z = zplane; return 3D point."""
    fs = f * SC; d_cam = np.array([(u - cam.W / 2 * SC) / fs, (v - cam.H / 2 * SC) / fs, 1.0])
    C = -R.T @ t; d = R.T @ d_cam; s = (zplane - C[2]) / d[2]; return C + s * d
def vid_blue(fr):
    v = cv2.resize(cv2.imread(f'/home/user/work/fr/f_{int(fr):03d}.png'), None, fx=SC, fy=SC, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(v, cv2.COLOR_BGR2HSV); h, s, vv = [hsv[..., i].astype(int) for i in range(3)]
    return (h > 95) & (h < 130) & (s > 110) & (vv > 40), v
def model_labels(S, names, R, t, f, W=1086, H=872):
    pts, _ = S.points(); lab = np.concatenate([np.full(len(g['ti']), g['i'] + 1, np.int32) for g in S.groups])
    Xc = pts @ R.T + t; z = Xc[:, 2]; fs = f * SC
    u = np.round(fs * Xc[:, 0] / z + cam.W / 2 * SC).astype(np.int64); v = np.round(fs * Xc[:, 1] / z + cam.H / 2 * SC).astype(np.int64)
    ok = np.where((u >= 0) & (u < W) & (v >= 0) & (v < H) & (z > 0))[0]; idx = v[ok] * W + u[ok]; order = np.argsort(-z[ok])
    L = np.zeros(W * H, np.int32); L[idx[order]] = lab[ok][order]; return L.reshape(H, W)
if __name__ == '__main__':
    J, B, P = glb.prims(sys.argv[1]); head = Head(P); S = Scene(P, head); names = [d['mat'] for d in P]
    blue_ids = [i + 1 for i, n in enumerate(names) if n in ('Material__50', 'Material__51')]
    frames = [k for k in T if 37 <= int(k) <= 54 or 98 <= int(k) <= 115]
    res = []
    for fr in sorted(frames, key=int):
        po = T[fr]; R = np.array(po['R']); t = np.array(po['t']); f = po['f']
        vb, v = vid_blue(fr); L = model_labels(S, names, R, t, f); mb = np.isin(L, blue_ids)
        out = []
        for xoff in (-0.03, 0.0, 0.03):
            top, _ = cam.proj(np.array([[xoff, 2.30, 0.30]]), R, t, f * SC, cam.W / 2 * SC, cam.H / 2 * SC)
            u = int(round(top[0, 0])); v0 = int(round(top[0, 1]))
            def first(mask):
                col = mask[v0:v0 + 160, u]; i = np.argmax(col) if col.any() else -1
                return None if i < 0 else v0 + i
            a, b = first(vb), first(mb)
            if a is None or b is None: continue
            ya = ray_plane_y(u, a, R, t, f, 0.16)[1]; yb = ray_plane_y(u, b, R, t, f, 0.16)[1]
            out.append((ya, yb))
        if out:
            o = np.array(out).mean(0); res.append(o); print(fr, 'collar top at centre (model units, plane z=0.16): video %.3f  model %.3f  diff %.3f' % (o[0], o[1], o[0] - o[1]))
    r = np.array(res); print('MEDIAN video %.3f model %.3f  -> lower the front collar by %.3f' % (np.median(r[:, 0]), np.median(r[:, 1]), np.median(r[:, 1] - r[:, 0])))
