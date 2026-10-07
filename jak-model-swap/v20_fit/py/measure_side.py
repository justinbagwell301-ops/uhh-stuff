import numpy as np, json, sys, cv2, glb
sys.path.insert(0, '/home/user/work/py')
import cam
from headmesh import Head
from scene import Scene
from measure_collar import vid_blue, model_labels, SC
T = json.load(open('/home/user/work/trk/track_final.json'))
def ray_plane_x(u, v, R, t, f, xplane):
    fs = f * SC; d = R.T @ np.array([(u - cam.W / 2 * SC) / fs, (v - cam.H / 2 * SC) / fs, 1.0]); C = -R.T @ t
    s = (xplane - C[0]) / d[0]; return C + s * d
J, B, P = glb.prims(sys.argv[1]); head = Head(P); S = Scene(P, head); names = [d['mat'] for d in P]
blue_ids = [i + 1 for i, n in enumerate(names) if n in ('Material__50', 'Material__51')]
frames = [k for k in T if 1 <= int(k) <= 11 or 58 <= int(k) <= 71 or 118 <= int(k) <= 131]
res = []
for fr in sorted(frames, key=int):
    po = T[fr]; R = np.array(po['R']); t = np.array(po['t']); f = po['f']
    vb, v = vid_blue(fr); L = model_labels(S, names, R, t, f); mb = np.isin(L, blue_ids)
    out = []
    for yy in (2.20, 2.24, 2.28):
        a3 = np.array([[-0.12, yy, 0.25]]); b3 = np.array([[-0.12, yy, -0.25]])        # line from front to back on his right side
        pa, _ = cam.proj(a3, R, t, f * SC, cam.W / 2 * SC, cam.H / 2 * SC); pb, _ = cam.proj(b3, R, t, f * SC, cam.W / 2 * SC, cam.H / 2 * SC)
        n = int(np.linalg.norm(pb - pa)); 
        if n < 5: continue
        q = np.round(pa + (pb - pa) * np.linspace(0, 1, n)[:, None]).astype(int)
        ok = (q[:, 0] >= 0) & (q[:, 0] < 1086) & (q[:, 1] >= 0) & (q[:, 1] < 872); q = q[ok]
        def first(mask):
            hit = mask[q[:, 1], q[:, 0]]
            return None if not hit.any() else q[np.argmax(hit)]
        a, b = first(vb), first(mb)
        if a is None or b is None: continue
        za = ray_plane_x(a[0], a[1], R, t, f, -0.12)[2]; zb = ray_plane_x(b[0], b[1], R, t, f, -0.12)[2]
        out.append((yy, za, zb))
    for yy, za, zb in out: res.append((yy, za, zb))
    if out: print(fr, ' '.join('y%.2f: video z %.3f model z %.3f' % o for o in out))
r = np.array(res)
for yy in (2.20, 2.24, 2.28):
    m = r[:, 0] == yy
    if m.any(): print('MEDIAN at y=%.2f: collar starts at z video %.3f, model %.3f -> move collar back by %.3f' % (yy, np.median(r[m, 1]), np.median(r[m, 2]), np.median(r[m, 2] - r[m, 1])))
