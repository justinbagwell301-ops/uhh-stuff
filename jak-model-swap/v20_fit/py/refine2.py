import numpy as np, json, cv2, sys
sys.path.insert(0, '/home/user/work/py')
from model import Model, render_idx
import cam
from refine import video_dt, bilinear, SC
from scipy.optimize import minimize
def feats(M, lab, buf, ymin=2.36):
    out = []
    for L in (2, 4):                                   # eye and goggle outlines
        m = (lab == L).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        b = m - cv2.erode(m, np.ones((3, 3), np.uint8)); ys, xs = np.nonzero(b); ii = buf[ys, xs]; out.append(ii[ii >= 0])
    # upper-face silhouette: skin against background, nose level and above, face only (no ears)
    m = (lab > 0).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    b = m - cv2.erode(m, np.ones((3, 3), np.uint8)); ys, xs = np.nonzero(b); ii = buf[ys, xs]; ii = ii[ii >= 0]
    X = M.pts[ii]; keep = (M.lab[ii] == 1) & (X[:, 1] > ymin) & (np.abs(X[:, 0]) < 0.33) & (X[:, 2] > 0.05)
    out.append(ii[keep])
    return np.unique(np.concatenate(out))
def fit(M, fr, R, t, f, tau=6.0, iters=3, D=None, verbose=True):
    if D is None: D = video_dt(fr)[0]
    H, W = D.shape; r0 = cv2.Rodrigues(np.asarray(R))[0].ravel(); t0 = np.array(t, float)
    best = None
    for it in range(iters):
        lab, buf = render_idx(M, cam.rodrigues(r0), t0, f * SC, cam.W / 2 * SC, cam.H / 2 * SC, W, H)
        fi = feats(M, lab, buf); X = M.pts[fi]
        def cost(p):
            uv, _ = cam.proj(X, cam.rodrigues(r0 + p[:3]), t0 + p[3:] * np.array([1, 1, 10.0]), f * SC, cam.W / 2 * SC, cam.H / 2 * SC)
            return np.mean(np.minimum(bilinear(D, uv), tau) ** 2)
        res = minimize(cost, np.zeros(6), method='Powell', options={'xtol': 1e-4, 'ftol': 1e-5, 'maxfev': 4000})
        r0 = r0 + res.x[:3]; t0 = t0 + res.x[3:] * np.array([1, 1, 10.0]); best = res.fun
        if verbose: print(f'  {fr} it{it} n={len(fi)} cost={res.fun:.2f}', flush=True)
    return cam.rodrigues(r0), t0, best
def yaw_starts(R, t, degs):
    """rotate the head about its own vertical axis (through head center) by each angle."""
    c = np.array([0, 2.55, 0.0]); out = []
    for d in degs:
        Ry = cam.rodrigues(np.array([0, np.radians(d), 0]))
        R2 = R @ Ry; t2 = t + R @ c - R2 @ c        # keep head center fixed in camera space
        out.append((d, R2, t2))
    return out
