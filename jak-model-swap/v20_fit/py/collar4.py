"""Apply per-sector collar height corrections (measured in a posed model) to the bind-pose collar."""
import numpy as np, json, sys, glb
sys.path.insert(0, '/home/user/work/py')
from glbwrite import write
from collar3 import ring, BLUE, NSEC, BASE, ZC
def deltas(meas_json, lo=-0.13, hi=0.04, min_n=10):
    M = json.load(open(meas_json)); d = np.full(NSEC, np.nan); ang = np.full(NSEC, np.nan)
    for s, v in M.items():
        s = int(s)
        if v['n'] >= min_n: d[s] = v['median'] - v['model']; ang[s] = v['angle']
    # symmetrize: sector s mirrors to the sector with angle -angle
    cen = (np.arange(NSEC) + 0.5) / NSEC * 2 * np.pi - np.pi
    mir = [int(np.argmin(np.abs(np.angle(np.exp(1j * (cen + c)))))) for c in cen]
    ds = np.array([np.nanmean([d[s], d[mir[s]]]) if not (np.isnan(d[s]) and np.isnan(d[mir[s]])) else np.nan for s in range(NSEC)])
    idx = np.arange(NSEC); ok = ~np.isnan(ds)
    ds = np.interp(idx, idx[ok], ds[ok], period=NSEC)
    for _ in range(2): ds = (np.roll(ds, 1) + 2 * ds + np.roll(ds, -1)) / 4
    return np.clip(ds, lo, hi), cen
def apply(src, dst, meas_json):
    ds, cen = deltas(meas_json)
    J, B, P = glb.prims(src); top = ring(P); hm = top[:, 1]
    idx = np.arange(NSEC); ok = ~np.isnan(hm); hm = np.interp(idx, idx[ok], hm[ok], period=NSEC)
    ratio = np.clip((hm + ds - BASE) / np.maximum(hm - BASE, 1e-6), 0.1, 1.25)
    newpos = {}
    for i, d in enumerate(P):
        if d['mat'] not in BLUE: continue
        X = d['POSITION'].astype(float); Y = X.copy()
        f = (np.arctan2(X[:, 0], X[:, 2] - ZC) + np.pi) / (2 * np.pi) * NSEC - 0.5
        r = np.interp(f, idx, ratio, period=NSEC); hi = X[:, 1] > BASE
        Y[hi, 1] = BASE + (X[hi, 1] - BASE) * r[hi]; newpos[i] = Y
    write(src, dst, newpos)
    for s in range(0, NSEC, 3): print(f'sector {s:2d} angle {np.degrees(cen[s]):7.1f}  delta {ds[s]:+.3f}  top {hm[s]:.3f} -> {hm[s]+ds[s]:.3f}')
if __name__ == '__main__':
    apply(sys.argv[1], sys.argv[2], sys.argv[3])
