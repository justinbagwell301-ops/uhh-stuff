import numpy as np, json, cv2, sys
sys.path.insert(0, '/home/user/work/py')
from model import Model, render_idx, feature_points
import cam
from scipy.optimize import minimize
SC = 0.5
def video_dt(fr):
    v = cv2.imread(f'/home/user/work/fr/f_{int(fr):03d}.png'); v = cv2.resize(v, None, fx=SC, fy=SC, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(cv2.cvtColor(v, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    e = cv2.Canny(g, 30, 80)
    return cv2.distanceTransform(255 - e, cv2.DIST_L2, 5), v, e
def bilinear(D, uv):
    H, W = D.shape; u = np.clip(uv[:, 0], 0, W - 1.001); v = np.clip(uv[:, 1], 0, H - 1.001)
    u0 = u.astype(int); v0 = v.astype(int); a = u - u0; b = v - v0
    return (D[v0, u0] * (1 - a) * (1 - b) + D[v0, u0 + 1] * a * (1 - b) + D[v0 + 1, u0] * (1 - a) * b + D[v0 + 1, u0 + 1] * a * b)
def refine(M, fr, R, t, f, iters=3, tau=6.0, labels=(2, 4)):
    D, v, e = video_dt(fr); H, W = D.shape
    r0 = cv2.Rodrigues(R)[0].ravel(); t0 = np.array(t, float)
    for it in range(iters):
        Rk = cam.rodrigues(r0)
        lab, buf = render_idx(M, Rk, t0, f * SC, cam.W / 2 * SC, cam.H / 2 * SC, W, H)
        fi = feature_points(M, lab, buf, labels); X = M.pts[fi]
        def cost(p):
            Rr = cam.rodrigues(r0 + p[:3]); tt = t0 + p[3:] * np.array([1, 1, 10.0])
            uv, _ = cam.proj(X, Rr, tt, f * SC, cam.W / 2 * SC, cam.H / 2 * SC)
            d = bilinear(D, uv)
            return np.mean(np.minimum(d, tau) ** 2)
        c0 = cost(np.zeros(6))
        res = minimize(cost, np.zeros(6), method='Powell', options={'xtol': 1e-4, 'ftol': 1e-5, 'maxfev': 3000})
        r0 = r0 + res.x[:3]; t0 = t0 + res.x[3:] * np.array([1, 1, 10.0])
        print(f'  frame {fr} it{it}: {len(fi)} feature pts, cost {c0:.2f} -> {res.fun:.2f}', flush=True)
    return cam.rodrigues(r0), t0
