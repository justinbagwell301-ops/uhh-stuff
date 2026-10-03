import numpy as np, json, sys, glb, cv2
sys.path.insert(0, '/home/user/work/py')
import cam
from fit4 import Samples, render_ids
from headmesh import Head
from scene import Scene
from contour import weights
from fit5 import lipzone
from fit6 import sample_normals
from fitshape2 import controls, Field
from fitshape3 import smooth_rows
from solve import jac, SC
from scipy.ndimage import maximum_filter, minimum_filter
TR = json.load(open('/home/user/work/trk/traces3.json')); KP = json.load(open('/home/user/work/trk/keyposes.json'))
def ss(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def weights3(V, eyes):
    w = weights(V, eyes); x, y, z = np.abs(V[:, 0]), V[:, 1], V[:, 2]
    nose = (1 - ss(x, 0.06, 0.10)) * ss(y, 2.33, 2.36) * ss(z, 0.25, 0.29)
    neck = ss(y, 2.12, 2.20)
    return w * (1 - nose) * neck
def maps(cur, nrm, smp, wfit, R, t, f, W=1086, H=872, jump=0.025, ny_thr=-0.35):
    buf, dep = render_ids(cur, R, t, f, W, H)
    depf = minimum_filter(np.where(np.isfinite(dep), dep, 1e9), 3)
    bf = buf.copy()
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (-1, -1)):
        hole = bf < 0; sh = np.roll(np.roll(buf, dy, 0), dx, 1); bf[hole] = sh[hole]
    bi = np.maximum(bf, 0); ok = (bf >= 0) & (smp.lab[bi] == 1) & (wfit[bi] > 0.15)
    far = maximum_filter(depf, size=5); sil = ok & (far - depf > jump)
    down = ok & (nrm[bi, 1] < ny_thr)
    down = cv2.morphologyEx(down.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    edge = down & ~cv2.erode(down.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    term = edge & ~np.roll(down, 2, 0)
    return {'sil': sil, 'term': term}, bf
def seg_obs(seg, om, bf, R, t, f, smax=14, W=1086, H=872):
    poly = np.array(seg['pts'], float) * SC
    sl = np.linalg.norm(np.diff(poly, axis=0), axis=1); L = np.concatenate([[0], np.cumsum(sl)])
    s = np.arange(0, L[-1], 1.5); P2 = np.stack([np.interp(s, L, poly[:, 0]), np.interp(s, L, poly[:, 1])], 1)
    T = np.gradient(P2, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9; Nn = np.stack([T[:, 1], -T[:, 0]], 1)
    hc, _ = cam.proj(np.array([[0, 2.42, 0.1]]), R, t, f * SC, cam.W / 2 * SC, cam.H / 2 * SC)
    Nn[np.einsum('ij,ij->i', Nn, P2 - hc) < 0] *= -1
    steps = np.arange(-smax, smax + 0.5, 0.5); steps = steps[np.argsort(np.abs(steps))]; out = []
    for q, n in zip(P2, Nn):
        for st in steps:
            x, y = np.round(q + st * n).astype(int)
            if 0 <= x < W and 0 <= y < H and om[y, x]: out.append((bf[y, x], n, -st)); break
    return out
def setup(src='/home/user/work/v18.glb', sigma=0.05):
    J_, BIN, P = glb.prims(src); head = Head(P)
    eyes = np.vstack([d['POSITION'] for d in P if d['mat'] in ('Material__74', 'Material__75')])
    V0 = head.V.copy(); w = weights3(V0, eyes); S = Scene(P, head); smp = Samples(S, head, w)
    wfield = smp.w.copy(); wfit = np.where(lipzone(smp.rest), 0, wfield)
    cs, cm = controls(V0, w); F = Field(V0, w, cs, cm, sigma)
    return P, head, V0, w, S, smp, wfield, wfit, F
if __name__ == '__main__':
    iters = int(sys.argv[1]); sigma = float(sys.argv[2]); lam = float(sys.argv[3]); lam_d = float(sys.argv[4]); lam_lip = float(sys.argv[5]); tag = sys.argv[6]
    P, head, V0, w, S, smp, wfield, wfit, F = setup(sigma=sigma)
    B0 = F.basis(V0, w); Sm = smooth_rows(F, lam_d)
    hs = np.where(wfield > 0)[0]; Bs = F.basis(smp.rest[hs], wfield[hs])
    lipv = np.where(lipzone(V0) & (w > 0.05))[0][::7]; Alip = lam_lip * F.basis(V0[lipv], w[lipv]).reshape(-1, F.K)
    a = np.zeros(F.K)
    for it in range(iters):
        cur = smp.rest.copy(); cur[hs] += Bs @ a; Vc = V0 + B0 @ a; nrm = sample_normals(S, head, Vc, len(cur))
        A_, b_, rep = [], [], []
        for fr, segs in TR.items():
            po = KP[fr]; R = np.array(po['R']); t = np.array(po['t']); f = po['f']
            M, bf = maps(cur, nrm, smp, wfit, R, t, f); n_all = []
            for seg in segs:
                obs = seg_obs(seg, M[seg['type']], bf, R, t, f)
                if not obs: continue
                pid = np.array([o[0] for o in obs]); n = np.array([o[1] for o in obs]); d = np.array([o[2] for o in obs])
                g = np.einsum('ki,kij->kj', n, jac(cur[pid], R, t, f)); B = F.basis(smp.rest[pid], wfield[pid])
                A_.append(np.einsum('kj,kjm->km', g, B) * seg['conf']); b_.append(d * seg['conf']); n_all.append(d)
            if n_all: d = np.concatenate(n_all); rep.append(f'{fr}:{len(d)}/{np.median(np.abs(d)):.1f}')
        A = np.vstack(A_); b = np.concatenate(b_)
        print('iter', it, ' '.join(rep), 'rms', np.sqrt(np.mean(b ** 2)).round(2), flush=True)
        Af = np.vstack([A, lam * np.eye(F.K), Sm, Alip]); bfv = np.concatenate([b + A @ a, np.zeros(F.K), np.zeros(len(Sm)), np.zeros(len(Alip))])
        a_new = np.linalg.lstsq(Af, bfv, rcond=None)[0]; a = a + 0.8 * (a_new - a)
        Dv = B0 @ a; print('   max |d|', np.linalg.norm(Dv, axis=1).max().round(4), flush=True)
        np.save(f'/home/user/work/trk/a_{tag}.npy', a); np.save(f'/home/user/work/trk/V_{tag}.npy', V0 + Dv)
