"""Per-sector collar top height measured from the video (front + side frames), applied to the collar."""
import numpy as np, json, sys, cv2, glb
sys.path.insert(0, '/home/user/work/py')
import cam
from headmesh import Head
from scene import Scene
from glbwrite import write
T = json.load(open('/home/user/work/trk/track_final.json')); SC = 0.5; W, H = 1086, 872
BLUE = ('Material__50', 'Material__51'); NSEC = 48; BASE = 2.06; ZC = 0.0
def ring(P):
    pts = np.vstack([d['POSITION'] for d in P if d['mat'] in BLUE]).astype(float)
    Q = pts[pts[:, 1] > BASE]; th = np.arctan2(Q[:, 0], Q[:, 2] - ZC); sec = ((th + np.pi) / (2 * np.pi) * NSEC).astype(int) % NSEC
    top = np.full((NSEC, 3), np.nan)
    for s in range(NSEC):
        m = sec == s
        if m.any(): top[s] = Q[m][np.argmax(Q[m, 1])]
    return top
def video_classes(fr):
    v = cv2.resize(cv2.imread(f'/home/user/work/fr/f_{int(fr):03d}.png'), None, fx=SC, fy=SC, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(v, cv2.COLOR_BGR2HSV); h, s, vv = [hsv[..., i].astype(int) for i in range(3)]
    blue = (h > 95) & (h < 130) & (s > 110) & (vv > 40)
    blue = cv2.morphologyEx(blue.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    return blue
def depth_and_labels(S, P, R, t, f):
    pts, _ = S.points(); lab = np.concatenate([np.full(len(g['ti']), 1 if P[g['i']]['mat'] in BLUE else (2 if P[g['i']]['mat'] == 'Material__79' else 3), np.uint8) for g in S.groups])
    Xc = pts @ R.T + t; z = Xc[:, 2]; fs = f * SC
    u = np.round(fs * Xc[:, 0] / z + cam.W / 2 * SC).astype(np.int64); v = np.round(fs * Xc[:, 1] / z + cam.H / 2 * SC).astype(np.int64)
    ok = np.where((u >= 0) & (u < W) & (v >= 0) & (v < H) & (z > 0))[0]; idx = v[ok] * W + u[ok]; order = np.argsort(-z[ok])
    D = np.full(W * H, np.inf); D[idx[order]] = z[ok][order]; L = np.zeros(W * H, np.uint8); L[idx[order]] = lab[ok][order]
    return D.reshape(H, W), L.reshape(H, W)
def measure(src, frames):
    J, B, P = glb.prims(src); head = Head(P); S = Scene(P, head); top = ring(P)
    meas = [[] for _ in range(NSEC)]
    for fr in frames:
        po = T[fr]; R = np.array(po['R']); t = np.array(po['t']); f = po['f']; fs = f * SC
        blue = video_classes(fr); D, L = depth_and_labels(S, P, R, t, f)
        for s in range(NSEC):
            if np.isnan(top[s, 0]): continue
            x, _, z = top[s]
            ys = np.linspace(min(top[s, 1] + 0.12, 2.45), BASE, 120)
            X3 = np.stack([np.full_like(ys, x), ys, np.full_like(ys, z)], 1)
            uv, zz = cam.proj(X3, R, t, fs, cam.W / 2 * SC, cam.H / 2 * SC); ui = np.round(uv).astype(int)
            ok = (ui[:, 0] >= 0) & (ui[:, 0] < W) & (ui[:, 1] >= 0) & (ui[:, 1] < H)
            if ok.sum() < 60: continue
            # visibility: the model's original collar top point must not be hidden behind the head/neck
            k0 = np.argmin(np.abs(ys - top[s, 1]))
            if not ok[k0]: continue
            if D[ui[k0, 1], ui[k0, 0]] < zz[k0] - 0.03 and L[ui[k0, 1], ui[k0, 0]] != 1: continue
            # segment must cover a real span in the image (not end-on)
            if np.linalg.norm(uv[0] - uv[-1]) < 15: continue
            b = blue[ui[ok, 1], ui[ok, 0]]; yy = ys[ok]
            # first run of >=3 blue pixels from the top
            idx = None
            for i in range(len(b) - 3):
                if b[i] and b[i + 1] and b[i + 2]: idx = i; break
            if idx is None or idx == 0: continue
            meas[s].append((fr, float(yy[idx])))
    return top, meas
if __name__ == '__main__':
    src = sys.argv[1]; frames = sorted(T, key=int)
    top, meas = measure(src, frames)
    out = {}
    for s in range(NSEC):
        v = np.array([m[1] for m in meas[s]])
        th = np.degrees(np.arctan2(top[s, 0], top[s, 2])) if not np.isnan(top[s, 0]) else np.nan
        if len(v): out[s] = {'n': len(v), 'median': float(np.median(v)), 'p25': float(np.percentile(v, 25)), 'p75': float(np.percentile(v, 75)), 'model': float(top[s, 1]), 'angle': float(th), 'z': float(top[s, 2]), 'x': float(top[s, 0])}
        print(f'sector {s:2d} angle {th:7.1f}  model top {top[s,1]:.3f}  video n={len(v):3d} ' + (f'median {np.median(v):.3f} (IQR {np.percentile(v,25):.3f}-{np.percentile(v,75):.3f})' if len(v) else ''))
    json.dump(out, open(sys.argv[2], 'w'))
