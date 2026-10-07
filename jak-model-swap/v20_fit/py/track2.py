"""Track head pose on every usable 10 fps frame, anchored on the hand-checked key-frame poses."""
import numpy as np, json, sys, cv2
sys.path.insert(0, '/home/user/work/py')
import cam
from model import Model, render_idx
from refine import video_dt, bilinear, SC
from refine2 import feats
from lm3d import landmarks
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Rot, Slerp
KP = json.load(open('/home/user/work/trk/keyposes.json'))
GOOD = ['4', '9', '13', '37', '42', '46', '61', '64', '67', '70', '100', '109', '121']
SEGS = [(1, 14), (37, 72), (98, 116), (118, 132)]
def anchor_pose(k):
    p = KP[str(k)]; return np.array(p['R']), np.array(p['t'])
def interp(f):
    """pose guess for frame f from anchors in the same segment."""
    seg = [s for s in SEGS if s[0] <= f <= s[1]][0]
    an = sorted(int(a) for a in GOOD if seg[0] <= int(a) <= seg[1])
    lo = [a for a in an if a <= f]; hi = [a for a in an if a >= f]
    if lo and hi:
        a, b = lo[-1], hi[0]
        if a == b: return anchor_pose(a)
        Ra, ta = anchor_pose(a); Rb, tb = anchor_pose(b); s = (f - a) / (b - a)
        R = Slerp([0, 1], Rot.from_matrix([Ra, Rb]))([s]).as_matrix()[0]
        return R, (1 - s) * ta + s * tb
    return anchor_pose(lo[-1] if lo else hi[0])
def fit(M, X3, fr, R0, t0, f=6000., tau=6.0, sig=5.0, iters=2):
    D = video_dt(fr)[0]; H, W = D.shape
    uv0, _ = cam.proj(X3, R0, t0, f * SC, cam.W / 2 * SC, cam.H / 2 * SC)
    r0 = cv2.Rodrigues(R0)[0].ravel(); tt0 = t0.copy(); best = None
    for it in range(iters):
        lab, buf = render_idx(M, cam.rodrigues(r0), tt0, f * SC, cam.W / 2 * SC, cam.H / 2 * SC, W, H)
        fi = feats(M, lab, buf); Xf = M.pts[fi]
        if len(fi) < 30: return R0, t0, 99.0, 0
        def cost(p):
            R = cam.rodrigues(r0 + p[:3]); t = tt0 + p[3:] * np.array([1, 1, 10.0])
            uv, _ = cam.proj(Xf, R, t, f * SC, cam.W / 2 * SC, cam.H / 2 * SC)
            ch = np.mean(np.minimum(bilinear(D, uv), tau) ** 2)
            ua, _ = cam.proj(X3, R, t, f * SC, cam.W / 2 * SC, cam.H / 2 * SC)
            return ch + np.mean(np.sum((ua - uv0) ** 2, 1)) / sig ** 2
        res = minimize(cost, np.zeros(6), method='Powell', options={'xtol': 1e-4, 'ftol': 1e-5, 'maxfev': 3000})
        r0 = r0 + res.x[:3]; tt0 = tt0 + res.x[3:] * np.array([1, 1, 10.0]); best = res.fun
    R = cam.rodrigues(r0)
    # pure edge cost at the result (for QA)
    uv, _ = cam.proj(Xf, R, tt0, f * SC, cam.W / 2 * SC, cam.H / 2 * SC)
    return R, tt0, float(np.mean(np.minimum(bilinear(D, uv), tau) ** 2)), len(fi)
if __name__ == '__main__':
    part, nparts = int(sys.argv[1]), int(sys.argv[2])
    frames = [f for s in SEGS for f in range(s[0], s[1] + 1)][part::nparts]
    M = Model('/home/user/work/v18.glb'); L3 = landmarks('/home/user/work/v18.glb')
    X3 = np.array([L3[k] for k in ('eyeR', 'eyeL', 'nose', 'lensR', 'gogL', 'earringR', 'earringL')])
    out = {}
    for fr in frames:
        R0, t0 = interp(fr)
        if str(fr) in GOOD:
            out[str(fr)] = {'R': R0.tolist(), 't': t0.tolist(), 'f': 6000., 'W': cam.W, 'H': cam.H, 'edge': 0.0, 'anchor': True}
        else:
            R, t, c, n = fit(M, X3, str(fr), R0, t0)
            out[str(fr)] = {'R': R.tolist(), 't': t.tolist(), 'f': 6000., 'W': cam.W, 'H': cam.H, 'edge': c, 'n': n, 'anchor': False}
        print(fr, out[str(fr)]['edge'], flush=True)
        json.dump(out, open(f'/home/user/work/trk/track2_{part}.json', 'w'))
