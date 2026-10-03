import numpy as np, json, sys, glb
sys.path.insert(0, '/home/user/work/py')
import fit4
from fit4 import Samples, trace_obs, build_rows
from headmesh import Head
from scene import Scene
from contour import weights
from fitshape2 import controls, Field
from fitshape3 import smooth_rows
fit4.TR = json.load(open('/home/user/work/trk/traces2.json'))
def ss(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def weights2(V, eyes):
    w = weights(V, eyes)
    x, y, z = np.abs(V[:, 0]), V[:, 1], V[:, 2]
    nose = (1 - ss(x, 0.06, 0.10)) * ss(y, 2.33, 2.36) * ss(z, 0.25, 0.29)
    return w * (1 - nose)
def lipzone(X):
    return (np.abs(X[:, 0]) < 0.12) & (X[:, 1] > 2.27) & (X[:, 1] < 2.42) & (X[:, 2] > 0.2)
if __name__ == '__main__':
    iters = int(sys.argv[1]); sigma = float(sys.argv[2]); lam = float(sys.argv[3]); lam_d = float(sys.argv[4]); lam_lip = float(sys.argv[5]); tag = sys.argv[6]
    J_, BIN, P = glb.prims('/home/user/work/v18.glb'); head = Head(P)
    eyes = np.vstack([d['POSITION'] for d in P if d['mat'] in ('Material__74', 'Material__75')])
    V0 = head.V.copy(); w = weights2(V0, eyes); S = Scene(P, head); smp = Samples(S, head, w)
    smp.w = np.where(lipzone(smp.rest), np.minimum(smp.w, 0.0), smp.w) * 1.0   # lips/nose never count as outline
    smp_w_field = Samples(S, head, w).w                                     # true weights for the field
    cs, cm = controls(V0, w); F = Field(V0, w, cs, cm, sigma); B0 = F.basis(V0, w); Sm = smooth_rows(F, lam_d)
    hs = np.where(smp_w_field > 0)[0]; Bs = F.basis(smp.rest[hs], smp_w_field[hs])
    # lip / mouth anchor rows: keep the mouth where it is
    lipv = np.where(lipzone(V0) & (w > 0.05))[0][::7]
    Alip = lam_lip * F.basis(V0[lipv], w[lipv]).reshape(-1, F.K)
    a = np.zeros(F.K); fit4_smp_w = smp.w
    for it in range(iters):
        cur = smp.rest.copy(); cur[hs] += Bs @ a
        smp.w = fit4_smp_w
        A_, b_, rep = [], [], []
        for fr in fit4.TR:
            obs, R, t, f, om = trace_obs(fr, cur, smp, F, smax=14)
            if not obs: rep.append(f'{fr}:0'); continue
            pid = np.array([o[0] for o in obs]); n = np.array([o[1] for o in obs]); d = np.array([o[2] for o in obs])
            from solve import jac
            Jm = jac(cur[pid], R, t, f); g = np.einsum('ki,kij->kj', n, Jm)
            B = F.basis(smp.rest[pid], smp_w_field[pid]); c = fit4.TR[fr]['conf']
            A_.append(np.einsum('kj,kjm->km', g, B) * c); b_.append(d * c); rep.append(f'{fr}:{len(d)}/{np.median(np.abs(d)):.1f}')
        A = np.vstack(A_); b = np.concatenate(b_)
        print('iter', it, ' '.join(rep), 'rms', np.sqrt(np.mean(b ** 2)).round(2), flush=True)
        Af = np.vstack([A, lam * np.eye(F.K), Sm, Alip]); bf = np.concatenate([b + A @ a, np.zeros(F.K), np.zeros(len(Sm)), np.zeros(len(Alip))])
        a_new = np.linalg.lstsq(Af, bf, rcond=None)[0]; a = a + 0.8 * (a_new - a)
        Dv = B0 @ a; print('   max |d|', np.linalg.norm(Dv, axis=1).max().round(4), ' lips max', np.linalg.norm(Dv[lipzone(V0)], axis=1).max().round(4), flush=True)
        np.save(f'/home/user/work/trk/a_{tag}.npy', a); np.save(f'/home/user/work/trk/V_{tag}.npy', V0 + Dv)
