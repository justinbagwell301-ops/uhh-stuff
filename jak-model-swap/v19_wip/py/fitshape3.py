import numpy as np, json, sys, glb
sys.path.insert(0, '/home/user/work/py')
from headmesh import Head
from scene import Scene
from contour import weights
from solve import jac
from fitshape import gather
from fitshape2 import controls, Field
def rows_for(obs, V, w, F, smax):
    R_, b_ = [], []
    for o in obs:
        k = np.abs(o['delta']) <= smax
        if not k.any(): continue
        J = jac(o['p'][k], o['R'], o['t'], o['f']); g = np.einsum('ki,kij->kj', o['n'][k], J)
        E = o['E'][k]
        Bm = 0.5 * (F.basis(V[E[:, 0]], w[E[:, 0]]) + F.basis(V[E[:, 1]], w[E[:, 1]]))
        R_.append(np.einsum('kj,kjm->km', g, Bm) * o['conf'][k][:, None]); b_.append(o['delta'][k] * o['conf'][k])
    return np.vstack(R_), np.concatenate(b_)
def smooth_rows(F, lam_d):
    D = []
    for i in range(len(F.cs)):
        for j in range(i + 1, len(F.cs)):
            if np.linalg.norm(F.cs[i] - F.cs[j]) < 2.0 * F.s:
                r = np.zeros((3, F.K))
                for q in range(3): r[q, 3 * i + q] = 1; r[q, 3 * j + q] = -1
                D.append(r)
    return np.vstack(D) * lam_d if D else np.zeros((0, F.K))
if __name__ == '__main__':
    iters = int(sys.argv[1]); sigma = float(sys.argv[2]); lam = float(sys.argv[3]); lam_d = float(sys.argv[4]); tag = sys.argv[5]
    J, BIN, P = glb.prims('/home/user/work/v18.glb'); head = Head(P)
    eyes = np.vstack([d['POSITION'] for d in P if d['mat'] in ('Material__74', 'Material__75')])
    V0 = head.V.copy(); w = weights(V0, eyes); S = Scene(P, head)
    cs, cm = controls(V0, w); F = Field(V0, w, cs, cm, sigma); B0 = F.basis(V0, w)
    Sm = smooth_rows(F, lam_d)
    a = np.zeros(F.K); V = V0.copy()
    for it in range(iters):
        obs, stats = gather(head, V, w, S)
        print('iter', it, ' '.join(f'{k}:{v[0]}/{v[1]:.1f}' for k, v in stats.items() if not k.startswith('auto')), flush=True)
        smax = 22 if it == 0 else 14            # half-res px
        A, b = rows_for(obs, V, w, F, smax)
        # Gauss-Newton on the total coefficients: A (a_new - a) = b
        Afull = np.vstack([A, lam * np.eye(F.K), Sm]); bfull = np.concatenate([b + A @ a, np.zeros(F.K), np.zeros(len(Sm))])
        a_new = np.linalg.lstsq(Afull, bfull, rcond=None)[0]
        a = a + 0.7 * (a_new - a)
        V = V0 + B0 @ a
        print('   rows', len(b), 'rms resid before', np.sqrt(np.mean(b ** 2)).round(2), ' max |d|', np.linalg.norm(B0 @ a, axis=1).max().round(4), flush=True)
        np.save(f'/home/user/work/trk/V_{tag}.npy', V); np.save(f'/home/user/work/trk/a_{tag}.npy', a)
    obs, stats = gather(head, V, w, S)
    print('final', ' '.join(f'{k}:{v[0]}/{v[1]:.1f}' for k, v in stats.items() if not k.startswith('auto')), flush=True)
