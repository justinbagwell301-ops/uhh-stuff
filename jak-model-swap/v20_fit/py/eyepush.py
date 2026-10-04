import numpy as np, json, sys, glb
sys.path.insert(0, '/home/user/work/py'); sys.path.insert(0, '/home/user/uhh-stuff/jak-model-swap/tools')
from eyelid import raycast, boundary_loop_radius
from headmesh import Head
from eyecheck import eyeT
def ss(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def push_field(head, margin=0.003, reach=0.03, smooth_it=25):
    """z-push for welded head vertices so the face covers the game eye outside each socket hole."""
    V = head.V; F = head.F; D = np.zeros(len(V))
    th = np.linspace(-np.pi, np.pi, 192, endpoint=False)
    for s in (1, -1):
        T = eyeT(s); c = np.array([s * 0.108, 2.48])
        box = lambda Q: (s * Q[:, 0] > 0.02) & (s * Q[:, 0] < 0.22) & (Q[:, 1] > 2.38) & (Q[:, 1] < 2.6) & (Q[:, 2] > 0.12)
        P0 = head.V; r = boundary_loop_radius(P0, F, c, th, box)
        # candidate vertices: front skin near this eye
        cand = np.where((s * V[:, 0] > 0.02) & (s * V[:, 0] < 0.22) & (V[:, 1] > 2.36) & (V[:, 1] < 2.62) & (V[:, 2] > 0.15))[0]
        d2 = V[cand, :2] - c; ang = np.arctan2(d2[:, 1], d2[:, 0]); rad = np.linalg.norm(d2, axis=1)
        rr = np.interp(ang, th, r, period=2 * np.pi); outside = rad >= rr - 1e-4
        cand = cand[outside]; dist_out = (rad - rr)[outside]
        ez = raycast(T, V[cand, 0], V[cand, 1])
        need = np.where(np.isnan(ez), 0, np.maximum(0, ez + margin - V[cand, 2]))
        D[cand] = np.maximum(D[cand], need)
    # smooth outward so the change blends into the cheek; never reduce the required push
    A = head.A; deg = np.asarray(A.sum(1)).ravel(); req = D.copy(); X = D.copy()
    for _ in range(smooth_it):
        X = np.maximum(req, (A @ X) / np.maximum(deg, 1)) * 0.98 + 0.02 * req
    return X
if __name__ == '__main__':
    J, B, P = glb.prims(sys.argv[1]); head = Head(P)
    D = push_field(head)
    m = D > 0.0005; V = head.V
    print('verts pushed >0.5mm', m.sum(), ' max push %.1f mm' % (D.max() * 1000))
    for lo, hi in ((0.0005, 0.005), (0.005, 0.01), (0.01, 0.02), (0.02, 1)):
        k = (D > lo) & (D <= hi)
        if k.any(): print(f'  push {lo*1000:.1f}-{hi*1000:.0f} mm: {k.sum()} verts, y {V[k,1].min():.3f}-{V[k,1].max():.3f}, |x| {np.abs(V[k,0]).min():.3f}-{np.abs(V[k,0]).max():.3f}')
    np.save('/home/user/work/trk/eyepush.npy', D)
