import numpy as np, sys, glb
sys.path.insert(0, '/home/user/work/py')
from glbwrite import write
BLUE = ('Material__50', 'Material__51')
CAP = 9.0
def collar_edge_target(z, a=2.224, b=-0.52):
    return np.minimum(a + b * z, CAP)
def reshape(P, a=2.224, b=-0.52, base=2.06, zc=0.0, nsec=48, smooth=2):
    pts = np.vstack([d['POSITION'] for d in P if d['mat'] in BLUE]).astype(float)
    sel = pts[:, 1] > base; Q = pts[sel]
    th = np.arctan2(Q[:, 0], Q[:, 2] - zc); sec = ((th + np.pi) / (2 * np.pi) * nsec).astype(int) % nsec
    hm = np.full(nsec, np.nan); zt = np.full(nsec, np.nan)
    for s in range(nsec):
        m = sec == s
        if m.any(): j = np.argmax(Q[m, 1]); hm[s] = Q[m][j, 1]; zt[s] = Q[m][j, 2]
    # fill / smooth around the ring
    idx = np.arange(nsec); ok = ~np.isnan(hm)
    hm = np.interp(idx, idx[ok], hm[ok], period=nsec); zt = np.interp(idx, idx[ok], zt[ok], period=nsec)
    for _ in range(smooth): hm = (np.roll(hm, 1) + 2 * hm + np.roll(hm, -1)) / 4; zt = (np.roll(zt, 1) + 2 * zt + np.roll(zt, -1)) / 4
    ht = np.minimum(hm, collar_edge_target(zt, a, b))            # only ever lower the collar
    ratio = np.clip((ht - base) / np.maximum(hm - base, 1e-6), 0.1, 1.0)
    newpos = {}
    for i, d in enumerate(P):
        if d['mat'] not in BLUE: continue
        X = d['POSITION'].astype(float); Y = X.copy()
        thx = np.arctan2(X[:, 0], X[:, 2] - zc); f = (thx + np.pi) / (2 * np.pi) * nsec - 0.5
        r = np.interp(f, np.arange(nsec), ratio, period=nsec)
        hi = X[:, 1] > base; Y[hi, 1] = base + (X[hi, 1] - base) * r[hi]
        newpos[i] = Y
    return newpos, hm, ht, zt
if __name__ == '__main__':
    src, dst = sys.argv[1], sys.argv[2]; a = float(sys.argv[3]) if len(sys.argv) > 3 else 2.224; b = float(sys.argv[4]) if len(sys.argv) > 4 else -0.52
    globals()['CAP'] = float(sys.argv[5]) if len(sys.argv) > 5 else 9.0
    J, B, P = glb.prims(src); newpos, hm, ht, zt = reshape(P, a, b)
    for s in range(0, 48, 4): print('sector %2d  z %.3f  model top %.3f -> %.3f' % (s, zt[s], hm[s], ht[s]))
    write(src, dst, newpos)
