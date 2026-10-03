import numpy as np, json, cv2, sys
sys.path.insert(0, '/home/user/work/py')
import cam
from scene import zbuffer
from contour import contour, search, SC
def observe(head, V, w, pts, lab, fr, po, R_in=24, R_out=24, prior=16, min_strength=10, min_skin=0.25):
    R = np.array(po['R']); t = np.array(po['t']); f = po['f']
    v = cv2.resize(cv2.imread(f'/home/user/work/fr/f_{int(fr):03d}.png'), None, fx=SC, fy=SC, interpolation=cv2.INTER_AREA); H, W = v.shape[:2]
    dep, L = zbuffer(pts, lab, R, t, f * SC, cam.W / 2 * SC, cam.H / 2 * SC, W, H)
    c = contour(head, V, w, R, t, f, dep)
    labimg = cv2.cvtColor(v, cv2.COLOR_BGR2LAB).astype(np.float32)
    sel = (w > 0.9) & (V[:, 1] > 2.3) & (V[:, 1] < 2.42) & (np.abs(V[:, 0]) > 0.04) & (np.abs(V[:, 0]) < 0.16)
    # only cheek points that face the camera and are visible
    Cc = -R.T @ t; vn = head.vert_normals(V); fa = np.einsum('ij,ij->i', vn, Cc - V) > 0
    rp = V[sel & fa]; uvr, zr = cam.proj(rp, R, t, f * SC, cam.W / 2 * SC, cam.H / 2 * SC); ui = np.round(uvr).astype(int)
    ok = (ui[:, 0] >= 0) & (ui[:, 0] < W) & (ui[:, 1] >= 0) & (ui[:, 1] < H)
    ui = ui[ok]; zr = zr[ok]; ok2 = zr <= dep[ui[:, 1], ui[:, 0]] + 0.02
    ref = np.median(labimg[ui[ok2, 1], ui[ok2, 0]], 0)
    if len(c['uv']) == 0: return None, v
    off, st, sk = search(labimg, ref, c['uv'], c['n'], R_in, R_out, prior)
    good = (st > min_strength) & (sk > min_skin)
    o = dict(E=c['E'][good], p=c['p'][good], n=c['n'][good], uv=c['uv'][good], delta=off[good], conf=np.minimum(st[good] / 30, 1.0),
             R=R, t=t, f=f, fr=fr, ref=ref, all_uv=c['uv'])
    return o, v
def draw(o, v, scale=3, size=150):
    im = v.copy()
    if o is not None:
        for u in o['all_uv']: cv2.circle(im, (int(u[0]), int(u[1])), 0, (255, 0, 0), -1)
        for (u, vv), n, d in zip(o['uv'], o['n'], o['delta']):
            p = (int(u), int(vv)); q = (int(round(u + n[0] * d)), int(round(vv + n[1] * d)))
            cv2.line(im, p, q, (0, 220, 255), 1); cv2.circle(im, p, 0, (0, 0, 255), -1); cv2.circle(im, q, 0, (0, 255, 0), -1)
        uvc, _ = cam.proj(np.array([[0, 2.36, 0.2]]), o['R'], o['t'], o['f'] * SC, cam.W / 2 * SC, cam.H / 2 * SC)
        cx, cy = np.clip(uvc[0].astype(int), size, [v.shape[1] - size, v.shape[0] - size])
    else:
        cx, cy = v.shape[1] // 2, v.shape[0] // 2
    crop = im[cy - size // 2 - 20:cy + size // 2 + 20, cx - size // 2 - 20:cx + size // 2 + 20]
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    return crop
