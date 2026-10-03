import numpy as np, json, sys, glb, os
sys.path.insert(0, '/home/user/work/py')
from multiprocessing import Pool
os.environ.setdefault('EYE_LO', '0.02'); os.environ.setdefault('EYE_HI', '0.07')
GROUPS = {'side': range(1, 12), 'q13': [13], 'frontA': range(37, 55), 'turn': range(56, 72), 'frontB': range(98, 116), 'prof': range(118, 132)}
def modes(V0, w):
    x, y, z = V0[:, 0], V0[:, 1], V0[:, 2]; ax = np.abs(x); lat = np.sign(x) * np.minimum(ax / 0.12, 1)
    lip = 1 - 0.85 * np.exp(-(x / 0.07) ** 2) * np.exp(-((y - 2.32) / 0.035) ** 2) * (z > 0.2)
    D2 = np.zeros_like(V0); D2[:, 2] = np.exp(-((y - 2.235) / 0.045) ** 2) * np.exp(-(x / 0.14) ** 2)
    D3 = np.zeros_like(V0); D3[:, 0] = lat * np.exp(-((y - 2.29) / 0.05) ** 2)
    D4 = np.zeros_like(V0); D4[:, 0] = lat * np.exp(-((y - 2.37) / 0.04) ** 2)
    return [D * (w * lip)[:, None] for D in (D2, D3, D4)]
_G = {}
def _init():
    from headmesh import Head
    from scene import Scene
    from fit4 import Samples
    from fit5 import lipzone
    from fit8 import weights8
    J, BIN, P = glb.prims('/home/user/work/v18.glb'); head = Head(P)
    eyes = np.vstack([d['POSITION'] for d in P if d['mat'] in ('Material__74', 'Material__75')])
    w = weights8(head.V, eyes, (2.02, 2.20)); S = Scene(P, head); smp = Samples(S, head, w)
    _G.update(head=head, S=S, smp=smp, wfit=np.where(lipzone(smp.rest), 0, smp.w), w=w, DT={})
def _score(args):
    from verify import score, video_bins
    fr, V, pose = args
    if fr not in _G['DT']: _G['DT'][fr] = video_bins(fr)
    R = np.array(pose['R']); t = np.array(pose['t'])
    return fr, score(_G['S'], _G['smp'], _G['wfit'], _G['head'], V, R, t, pose['f'], _G['DT'][fr])[0]
class Scorer:
    def __init__(self, nproc=3):
        self.T = json.load(open('/home/user/work/trk/track_final.json')); self.pool = Pool(nproc, initializer=_init)
    def __call__(self, V):
        res = dict(self.pool.map(_score, [(k, V, self.T[k]) for k in self.T], chunksize=4))
        g = {n: np.nanmean([res[str(k)] for k in r if str(k) in res]) for n, r in GROUPS.items()}
        return float(np.mean(list(g.values()))), g, res
if __name__ == '__main__':
    from headmesh import Head
    from fit8 import weights8
    J, BIN, P = glb.prims('/home/user/work/v18.glb'); head = Head(P); V0 = head.V
    eyes = np.vstack([d['POSITION'] for d in P if d['mat'] in ('Material__74', 'Material__75')]); w = weights8(V0, eyes, (2.02, 2.20))
    D1 = np.load('/home/user/work/trk/V_t12_fair6.npy') - V0; M = [D1] + modes(V0, w)
    sc = Scorer(); cache = {}
    def ev(p):
        key = tuple(np.round(p, 4))
        if key not in cache:
            V = V0 + sum(pi * Mi for pi, Mi in zip(p, M)); cache[key] = sc(V)
            print('p=', key, 'score %.3f' % cache[key][0], {k: round(v, 2) for k, v in cache[key][1].items()}, flush=True)
        return cache[key][0]
    p = np.array([1.0, 0.0, 0.0, 0.0]); best = ev(p)
    steps = [0.5, 0.012, 0.012, 0.01]
    for rnd in range(2):
        for i in range(4):
            for d in (+1, -1):
                q = p.copy(); q[i] += d * steps[i]
                if i == 0 and not (0 <= q[i] <= 1.6): continue
                s = ev(q)
                while s < best - 1e-3:
                    p, best = q, s; q = p.copy(); q[i] += d * steps[i]
                    if i == 0 and not (0 <= q[i] <= 1.6): break
                    s = ev(q)
        steps = [s / 2 for s in steps]
    print('BEST', p, best)
    np.save('/home/user/work/trk/combo_p.npy', p)
    np.save('/home/user/work/trk/V_combo.npy', V0 + sum(pi * Mi for pi, Mi in zip(p, M)))
