import numpy as np, sys, glb, os
sys.path.insert(0, '/home/user/work/py')
os.environ.setdefault('EYE_LO', '0.02'); os.environ.setdefault('EYE_HI', '0.07')
from combo import Scorer, modes
from headmesh import Head
from fit8 import weights8
from crease import report
from fit5 import lipzone
if __name__ == '__main__':
    J, BIN, P = glb.prims('/home/user/work/v18.glb'); head = Head(P); V0 = head.V
    eyes = np.vstack([d['POSITION'] for d in P if d['mat'] in ('Material__74', 'Material__75')]); w = weights8(V0, eyes, (2.02, 2.20))
    M = [np.load('/home/user/work/trk/V_t12_fair6.npy') - V0] + modes(V0, w)
    sc = Scorer(4); lz = lipzone(V0)
    for p in [(1.0, 0, 0.012, 0.01), (1.0, 0.012, 0.012, 0.01), (1.1, 0.008, 0.015, 0.01), (1.0, 0, 0.018, 0.01), (1.0, 0, 0.012, 0)]:
        V = V0 + sum(pi * Mi for pi, Mi in zip(p, M)); s, g, _ = sc(V)
        print(p, 'score %.3f' % s, {k: round(v, 2) for k, v in g.items()}, 'lips %.4f' % np.linalg.norm((V - V0)[lz], axis=1).max(), flush=True)
        report(head, V0, V, w, '   ')
        np.save('/home/user/work/trk/V_c2_%s.npy' % '_'.join(str(x) for x in p), V)
