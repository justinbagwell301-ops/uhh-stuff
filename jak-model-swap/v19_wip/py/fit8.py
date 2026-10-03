import numpy as np, json, sys, glb, os
sys.path.insert(0, '/home/user/work/py')
import fit7
from fit7 import maps, seg_obs, TR, KP
from fit4 import Samples
from headmesh import Head
from scene import Scene
from contour import weights
from fit5 import lipzone
from fit6 import sample_normals
from fitshape2 import controls, Field
from fitshape3 import smooth_rows
from solve import jac
from crease import report
def ss(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def weights8(V, eyes, neck=(2.02, 2.20)):
    w = weights(V, eyes) / np.maximum(ss(V[:, 1], 2.08, 2.17), 1e-9) * (V[:, 1] > 2.0)   # undo the old neck ramp
    w = np.nan_to_num(w).clip(0, 1)
    x, y, z = np.abs(V[:, 0]), V[:, 1], V[:, 2]
    nose = (1 - ss(x, 0.06, 0.10)) * ss(y, 2.33, 2.36) * ss(z, 0.25, 0.29)
    return w * (1 - nose) * ss(y, *neck)
if __name__ == '__main__':
    iters, sigma, lam, lam_d, lam_lip, lam_lap = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
    neck = (float(sys.argv[7]), float(sys.argv[8])); tag = sys.argv[9]
    J_, BIN, P = glb.prims('/home/user/work/v18.glb'); head = Head(P)
    eyes = np.vstack([d['POSITION'] for d in P if d['mat'] in ('Material__74', 'Material__75')])
    V0 = head.V.copy(); w = weights8(V0, eyes, neck); S = Scene(P, head); smp = Samples(S, head, w)
    wfield = smp.w.copy(); wfit = np.where(lipzone(smp.rest), 0, wfield)
    ncs, ncm = int(os.environ.get('NCS', 22)), int(os.environ.get('NCM', 7))
    cs, cm = controls(V0, w, ncs, ncm); F = Field(V0, w, cs, cm, sigma)
    B0 = F.basis(V0, w); Sm = smooth_rows(F, lam_d)
    hs = np.where(wfield > 0)[0]; Bs = F.basis(smp.rest[hs], wfield[hs])
    lipv = np.where(lipzone(V0) & (w > 0.05))[0][::7]; Alip = lam_lip * F.basis(V0[lipv], w[lipv]).reshape(-1, F.K)
    # fairness: Laplacian of the displacement field on the free region
    fv = np.where(w > 0.01)[0]; Lr = head.L.tocsr()[fv]
    LB = (Lr @ B0.reshape(len(V0), -1)).reshape(len(fv), 3, F.K)[::3].reshape(-1, F.K) * lam_lap
    a = np.zeros(F.K)
    for it in range(iters):
        cur = smp.rest.copy(); cur[hs] += Bs @ a; Vc = V0 + B0 @ a; nrm = sample_normals(S, head, Vc, len(cur))
        A_, b_, rep = [], [], []
        for fr, segs in TR.items():
            po = KP[fr]; R = np.array(po['R']); t = np.array(po['t']); f = po['f']
            M, bfb = maps(cur, nrm, smp, wfit, R, t, f); n_all = []
            for seg in segs:
                obs = seg_obs(seg, M[seg['type']], bfb, R, t, f)
                if not obs: continue
                pid = np.array([o[0] for o in obs]); n = np.array([o[1] for o in obs]); d = np.array([o[2] for o in obs])
                g = np.einsum('ki,kij->kj', n, jac(cur[pid], R, t, f)); B = F.basis(smp.rest[pid], wfield[pid])
                A_.append(np.einsum('kj,kjm->km', g, B) * seg['conf']); b_.append(d * seg['conf']); n_all.append(d)
            if n_all: d = np.concatenate(n_all); rep.append(f'{fr}:{np.median(np.abs(d)):.1f}')
        A = np.vstack(A_); b = np.concatenate(b_)
        print('iter', it, ' '.join(rep), 'rms', np.sqrt(np.mean(b ** 2)).round(2), flush=True)
        Af = np.vstack([A, lam * np.eye(F.K), Sm, Alip, LB])
        bfv = np.concatenate([b + A @ a, np.zeros(F.K), np.zeros(len(Sm)), np.zeros(len(Alip)), np.zeros(len(LB))])
        a_new = np.linalg.lstsq(Af, bfv, rcond=None)[0]; a = a + 0.8 * (a_new - a)
        Dv = B0 @ a; print('   max |d|', np.linalg.norm(Dv, axis=1).max().round(4), flush=True)
        np.save(f'/home/user/work/trk/a_{tag}.npy', a); np.save(f'/home/user/work/trk/V_{tag}.npy', V0 + Dv)
    report(head, V0, V0 + B0 @ a, w, tag)
