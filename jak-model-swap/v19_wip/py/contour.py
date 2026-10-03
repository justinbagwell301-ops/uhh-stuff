import numpy as np, cv2
import cam
SC = 0.5
import os
EYE_LO, EYE_HI = float(os.environ.get("EYE_LO", 0.012)), float(os.environ.get("EYE_HI", 0.045))
def weights(V, eyes):
    """how free each head vertex is to move: lower face only."""
    def ss(x, a, b):
        t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
    y, x, z = V[:, 1], np.abs(V[:, 0]), V[:, 2]
    w = (1 - ss(y, 2.415, 2.475)) * ss(y, 2.08, 2.17) * ss(z, -0.12, -0.02) * (1 - ss(x, 0.25, 0.33))
    from scipy.spatial import cKDTree
    d, _ = cKDTree(eyes).query(V)
    w *= ss(d, EYE_LO, EYE_HI)
    return w
def contour(head, V, w, R, t, f, dep, wmin=0.25):
    C = -R.T @ t
    F = head.F; fn = head.face_normals(V); cen = V[F].mean(1)
    s = np.einsum('ij,ij->i', fn, C - cen) > 0
    E = head.E; EF = head.EF; m = s[EF[:, 0]] != s[EF[:, 1]]
    E = E[m]; m2 = (w[E[:, 0]] > wmin) & (w[E[:, 1]] > wmin) & (V[E[:, 0], 1] > 2.12)
    E = E[m2]
    p = 0.5 * (V[E[:, 0]] + V[E[:, 1]])
    vn = head.vert_normals(V); n3 = vn[E[:, 0]] + vn[E[:, 1]]; nn = np.linalg.norm(n3, axis=1)
    ok = nn > 1e-6; E = E[ok]; p = p[ok]; n3 = n3[ok] / nn[ok, None]
    uv, z = cam.proj(p, R, t, f * SC, cam.W / 2 * SC, cam.H / 2 * SC)
    uv2, _ = cam.proj(p + 0.01 * n3, R, t, f * SC, cam.W / 2 * SC, cam.H / 2 * SC)
    nd = uv2 - uv; nd /= np.linalg.norm(nd, axis=1, keepdims=True) + 1e-9
    Hh, Ww = dep.shape
    def samp(q):
        qi = np.clip(np.round(q).astype(int), 0, [Ww - 1, Hh - 1]); return dep[qi[:, 1], qi[:, 0]]
    din = np.minimum(samp(uv - 1.5 * nd), samp(uv))
    dout = np.minimum(samp(uv + 2.5 * nd), samp(uv + 4.0 * nd))
    vis = (z <= din + 0.06) & np.all(np.isfinite(nd), 1) & (dout > z + 0.04)
    return dict(E=E[vis], p=p[vis], uv=uv[vis], n=nd[vis], z=z[vis])
def search(img_lab, ref, uv, n, R_in=16, R_out=16, prior=9.0):
    """find video edge along each normal. returns signed offset (px, + = outward) and strength."""
    s = np.arange(-R_in - 4, R_out + 5, 1.0)
    P = uv[:, None, :] + s[None, :, None] * n[:, None, :]
    mx = P[..., 0].astype(np.float32); my = P[..., 1].astype(np.float32)
    prof = np.stack([cv2.remap(img_lab[..., k], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for k in range(3)], -1)
    K = 3; best = np.zeros(len(uv)); strength = np.zeros(len(uv)); k0 = 4
    cs = np.cumsum(np.pad(prof, ((0, 0), (1, 0), (0, 0))), 1)
    idx = np.arange(k0, len(s) - k0)
    inner = (cs[:, idx] - cs[:, idx - K]) / K; outer = (cs[:, idx + 1 + K] - cs[:, idx + 1]) / K
    step = np.linalg.norm(inner - outer, axis=-1)
    skin_in = np.exp(-np.linalg.norm(inner - ref[None, None], axis=-1) ** 2 / (2 * 18.0 ** 2))
    score = step * (0.3 + 0.7 * skin_in) * np.exp(-s[idx] ** 2 / (2 * prior ** 2))[None]
    j = score.argmax(1)
    return s[idx][j], step[np.arange(len(uv)), j], skin_in[np.arange(len(uv)), j]
