import numpy as np, sys, glb
sys.path.insert(0, '/home/user/work/py')
from scipy.interpolate import griddata
from glbwrite import write
def brow_tf(src, dst, scale=0.75, ang=12.0, dy=0.018, thick=1.0):
    J, B, P = glb.prims(src)
    head = [d for d in P if d['mat'] == 'Material__79'][0]['POSITION'].astype(float)
    F = head[(head[:, 1] > 2.40) & (head[:, 1] < 2.70) & (np.abs(head[:, 0]) < 0.26) & (head[:, 2] > 0.15)]
    # front-most skin z on a grid
    key = np.round(F[:, :2] / 0.004).astype(int); order = np.lexsort((-F[:, 2], key[:, 1], key[:, 0]))
    Fs = F[order]; ks = key[order]; first = np.ones(len(ks), bool); first[1:] = np.any(ks[1:] != ks[:-1], axis=1); F = Fs[first]
    zskin = lambda x, y: griddata(F[:, :2], F[:, 2], np.stack([x, y], 1), method='linear')
    newpos = {}
    for i, d in enumerate(P):
        if d['mat'] != 'Material__76': continue
        X = d['POSITION'].astype(float); Y = X.copy(); m = X[:, 1] > 2.45
        off = X[m, 2] - zskin(X[m, 0], X[m, 1])
        for s in (1, -1):
            ms = m & (np.sign(X[:, 0]) == s)
            if not ms.any(): continue
            ax = np.abs(X[ms, 0]); x_in = ax.min(); inner = ax < x_in + 0.02; y_in = X[ms][inner, 1].mean()
            qx = ax - x_in; qy = X[ms, 1] - y_in; qx = qx * scale
            a = np.radians(ang); qx2 = qx * np.cos(a) - qy * np.sin(a); qy2 = qx * np.sin(a) + qy * np.cos(a)
            Y[ms, 0] = s * (x_in + qx2); Y[ms, 1] = y_in + qy2 + dy
            if thick != 1.0:
                c = np.polyfit(np.abs(Y[ms, 0]), Y[ms, 1], 2); yc = np.polyval(c, np.abs(Y[ms, 0]))
                Y[ms, 1] = yc + (Y[ms, 1] - yc) * thick
        zs = zskin(Y[m, 0], Y[m, 1]); ok = np.isfinite(zs) & np.isfinite(off)
        Ym = Y[m]; Ym[ok, 2] = zs[ok] + off[ok]; Y[m] = Ym
        newpos[i] = Y
    write(src, dst, newpos)
if __name__ == '__main__':
    brow_tf(sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6]) if len(sys.argv) > 6 else 1.0)
