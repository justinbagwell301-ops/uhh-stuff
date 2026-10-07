import numpy as np, sys, glb, os
sys.path.insert(0, '/home/user/work/py')
os.environ.setdefault('EYE_LO', '0.02'); os.environ.setdefault('EYE_HI', '0.07')
from headmesh import Head
from fit8 import weights8
from fit5 import lipzone
def smooth(head, V, mask, it):
    A = head.A; deg = np.asarray(A.sum(1)).ravel(); X = V.copy(); m = mask[:, None]
    for _ in range(it):
        Xn = (A @ X) / np.maximum(deg, 1)[:, None]; X = np.where(m, 0.5 * X + 0.5 * Xn, X)
    return X
def fill(head, V, w, k=1.0, it=150, region=None):
    """move vertices outward toward a heavily smoothed copy of the surface wherever they sit below it (hollows)."""
    free = w > 0.01
    Vs = smooth(head, V, free, it); n = head.vert_normals(V)
    d = np.einsum('ij,ij->i', Vs - V, n)                  # >0: vertex lies below the smoothed surface (a hollow)
    keep = (1 - lipzone_soft(head.V)) * w * (region if region is not None else 1)
    return V + k * np.maximum(d, 0)[:, None] * n * keep[:, None], d
def lipzone_soft(V):
    x, y, z = np.abs(V[:, 0]), V[:, 1], V[:, 2]
    return np.exp(-(x / 0.075) ** 2) * np.exp(-((y - 2.33) / 0.045) ** 2) * (z > 0.18)
if __name__ == '__main__':
    J, BIN, P = glb.prims('/home/user/work/v18.glb'); head = Head(P); V0 = head.V
    eyes = np.vstack([d['POSITION'] for d in P if d['mat'] in ('Material__74', 'Material__75')]); w = weights8(V0, eyes, (2.02, 2.20))
    V20 = np.load('/home/user/work/trk/V_t12_fair6.npy')
    for k, it in [(0.6, 150), (1.0, 150), (1.0, 400)]:
        V, d = fill(head, V20, w, k, it)
        D = V - V20; nm = np.linalg.norm(D, axis=1)
        top = np.argsort(-nm)[:200]
        print(f'k={k} it={it}: max fill {nm.max():.4f}, verts moved >2mm {(nm > 0.002).sum()}, biggest at y {np.median(V0[top,1]):.3f} |x| {np.median(np.abs(V0[top,0])):.3f} z {np.median(V0[top,2]):.3f}')
        np.save(f'/home/user/work/trk/V_fill_{k}_{it}.npy', V)

def visible_verts(head, P, poses, V, step=4):
    """vertices seen by the camera in at least one tracked pose (outer skin, not mouth interior)."""
    import cam
    from scene import Scene, zbuffer
    S = Scene(P, head); pts, lab = S.points(V); vis = np.zeros(len(V), bool)
    for k in list(poses)[::step]:
        p = poses[k]; R = np.array(p['R']); t = np.array(p['t']); f = p['f'] * 0.5
        dep, _ = zbuffer(pts, lab, R, t, f, cam.W / 4, cam.H / 4, 1086, 872)
        uv, z = cam.proj(V, R, t, f, cam.W / 4, cam.H / 4); ui = np.round(uv).astype(int)
        ok = (ui[:, 0] >= 0) & (ui[:, 0] < 1086) & (ui[:, 1] >= 0) & (ui[:, 1] < 872)
        d = np.full(len(V), -np.inf); d[ok] = dep[ui[ok, 1], ui[ok, 0]]
        vis |= ok & (z <= d + 0.006)
    return vis
def region_mask(V0):
    x, y, z = np.abs(V0[:, 0]), V0[:, 1], V0[:, 2]
    sides = (x > 0.06) & (y > 2.12) & (y < 2.43)
    under = (y < 2.25) & (y > 2.10)
    return (sides | under) & ~((x < 0.08) & (y > 2.26) & (z > 0.15))
