import numpy as np, json, cv2, sys
sys.path.insert(0, '/home/user/work/py')
import cam
from model import Model, render_idx
from refine import video_dt, bilinear, SC
from refine2 import feats
from lm3d import landmarks
from scipy.optimize import minimize
BASE = np.diag([1., -1., -1.])
def rot(yaw, pitch, roll):
    return cam.rodrigues(np.array([0, np.radians(yaw), 0])) @ cam.rodrigues(np.array([np.radians(pitch), 0, 0])) @ cam.rodrigues(np.array([0, 0, np.radians(roll)]))
def trans_for(R, X, x, f, depth_guess=9.0):
    """best translation for fixed rotation (iterative linear least squares)."""
    t = np.array([0, 0, depth_guess]) - R @ np.array([0, 2.5, 0.15])
    for _ in range(8):
        Xc = X @ R.T + t; z = Xc[:, 2]
        A = []; b = []
        for i in range(len(X)):
            # f*(Xc+t)/z = x - c  ->  f*(Xr_x + tx) - (x-c)*(Xr_z+tz) = 0 (linear in t)
            Xr = R @ X[i]; u = x[i, 0] - cam.W / 2; v = x[i, 1] - cam.H / 2
            A.append([f, 0, -u]); b.append(u * Xr[2] - f * Xr[0])
            A.append([0, f, -v]); b.append(v * Xr[2] - f * Xr[1])
        t = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]
    return t
def lm_err(R, t, f, X, x):
    uv, _ = cam.proj(X, R, t, f); return np.linalg.norm(uv - x, axis=1)
def fit_frame(M, L3, lm, fr, f=6000., lam=0.05, tau=6.0, verbose=True):
    names = list(lm); X = np.array([L3[n] for n in names]); x = np.array([lm[n] for n in names], float)
    # 1) coarse grid over rotation, translation solved from landmarks
    cands = []
    for yaw in range(-90, 91, 10):
        for pitch in (-25, -12, 0, 12, 25):
            for roll in (-25, -12, 0, 12, 25):
                R = BASE @ rot(yaw, pitch, roll); t = trans_for(R, X, x, f)
                if t[2] <= 0: continue
                e = lm_err(R, t, f, X, x); cands.append((np.mean(e ** 2), yaw, pitch, roll, R, t))
    cands.sort(key=lambda c: c[0])
    D = video_dt(fr)[0]; H, W = D.shape; best = None
    seen = []
    for c in cands:
        if len(seen) >= 6: break
        if any(abs(c[1] - s[0]) < 15 and abs(c[2] - s[1]) < 12 and abs(c[3] - s[2]) < 12 for s in seen): continue
        seen.append(c[1:4])
        r0 = cv2.Rodrigues(c[4])[0].ravel(); t0 = c[5].copy()
        for it in range(3):
            lab, buf = render_idx(M, cam.rodrigues(r0), t0, f * SC, cam.W / 2 * SC, cam.H / 2 * SC, W, H)
            fi = feats(M, lab, buf); Xf = M.pts[fi]
            if len(fi) < 30: break
            def cost(p):
                R = cam.rodrigues(r0 + p[:3]); t = t0 + p[3:] * np.array([1, 1, 10.0])
                uv, _ = cam.proj(Xf, R, t, f * SC, cam.W / 2 * SC, cam.H / 2 * SC)
                ch = np.mean(np.minimum(bilinear(D, uv), tau) ** 2)
                le = lm_err(R, t, f, X, x) * SC
                return ch + lam * np.mean(np.minimum(le ** 2, 400))
            res = minimize(cost, np.zeros(6), method='Powell', options={'xtol': 1e-4, 'ftol': 1e-5, 'maxfev': 4000})
            r0 = r0 + res.x[:3]; t0 = t0 + res.x[3:] * np.array([1, 1, 10.0])
        if len(fi) < 30: continue
        R = cam.rodrigues(r0); le = lm_err(R, t0, f, X, x)
        if verbose: print(f'  {fr} start yaw{c[1]} p{c[2]} r{c[3]}: cost {res.fun:.2f} lm {le.round(1)}', flush=True)
        if best is None or res.fun < best[0]: best = (res.fun, R, t0, le)
    return best
if __name__ == '__main__':
    M = Model('/home/user/work/v18.glb'); L3 = landmarks('/home/user/work/v18.glb')
    LM = json.load(open('/home/user/work/trk/lm2d_v2.json'))
    frames = sys.argv[2].split(',') if len(sys.argv) > 2 else list(LM)
    out = {}
    try: out = json.load(open(sys.argv[1]))
    except Exception: pass
    for fr in frames:
        b = fit_frame(M, L3, LM[fr], fr)
        out[fr] = {'R': b[1].tolist(), 't': b[2].tolist(), 'f': 6000., 'W': cam.W, 'H': cam.H, 'cost': float(b[0]), 'lm': b[3].round(1).tolist()}
        print('BEST', fr, round(b[0], 2), b[3].round(1), flush=True)
        json.dump(out, open(sys.argv[1], 'w'))
