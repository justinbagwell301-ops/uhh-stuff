import numpy as np, glb, sys, json
sys.path.insert(0, '/home/user/work/py')
from headmesh import Head
from glbrebuild import rebuild
NAMES = None
def build_neck(src, dst, a=0.088, b=0.095, z0=0.05, yb=1.98, NR=8, ease=0.6, bottom_w=(('neckA', 0.6), ('chest', 0.4)), extra=None):
    sys.path.insert(0, '/home/user/uhh-stuff/jak-model-swap/tools'); import skel
    J, BIN, P = glb.prims(src); head = Head(P); pi = head.pi; d = P[pi]
    V = head.V; F = head.F
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); es = np.sort(e, 1)
    u, c = np.unique(es, axis=0, return_counts=True); B = u[c == 1]
    B = B[(V[B[:, 0], 1] > 2.0) & (V[B[:, 0], 1] < 2.30) & (np.abs(V[B[:, 0], 0]) < 0.2) & (V[B[:, 1], 1] > 2.0)]
    from collections import defaultdict
    adj = defaultdict(list)
    for p, q in B: adj[p].append(q); adj[q].append(p)
    start = min(adj, key=lambda k: V[k, 1]); loop = [start]; prev = None; cur = start
    while True:
        nx = [n for n in adj[cur] if n != prev and n not in loop]
        if not nx: break
        prev, cur = cur, nx[0]; loop.append(cur)
    assert start in adj[loop[-1]], 'neck loop not closed'
    L = np.array(loop); n = len(L)
    X0 = V[L].copy(); inv = head.inv
    pv = np.array([np.where(inv == k)[0][0] for k in L])          # one prim vertex per loop vertex
    th = np.arctan2(X0[:, 0], X0[:, 2] - z0)
    E = np.stack([a * np.sin(th), np.full(n, yb), z0 + b * np.cos(th)], 1)
    rings = []
    for r in range(1, NR + 1):
        s = r / NR; ex = s ** ease
        R = np.empty_like(X0); R[:, [0, 2]] = (1 - ex) * X0[:, [0, 2]] + ex * E[:, [0, 2]]; R[:, 1] = X0[:, 1] + (yb - X0[:, 1]) * s
        if extra is not None: R = extra(R, s, th)
        rings.append(R)
    newP = np.vstack(rings); nv0 = len(d['POSITION'])
    idx = lambda r, i: pv[i % n] if r == 0 else nv0 + (r - 1) * n + (i % n)
    tris = []
    for r in range(NR):
        for i in range(n):
            tris.append([idx(r, i), idx(r, i + 1), idx(r + 1, i + 1)]); tris.append([idx(r, i), idx(r + 1, i + 1), idx(r + 1, i)])
    tris = np.array(tris)
    allP = np.vstack([d['POSITION'].astype(float), newP])
    # orientation: outward from the neck axis
    cen = allP[tris].mean(1); nrm = np.cross(allP[tris[:, 1]] - allP[tris[:, 0]], allP[tris[:, 2]] - allP[tris[:, 0]])
    out = cen - np.stack([np.zeros(len(cen)), cen[:, 1], np.full(len(cen), z0)], 1)
    if np.mean(np.einsum('ij,ij->i', nrm, out) > 0) < 0.5: tris = tris[:, [0, 2, 1]]
    # weights: blend loop weights into the bottom weights
    J4 = d['JOINTS_0']; W4 = d['WEIGHTS_0'].astype(float)
    jb = [skel.NAMES.index(k) for k, _ in bottom_w]; wb = np.array([w for _, w in bottom_w])
    NJ, NW = [], []
    for r in range(1, NR + 1):
        s = r / NR
        for i in range(n):
            acc = {}
            for j, wt in zip(J4[pv[i]], W4[pv[i]]):
                if wt > 0: acc[int(j)] = acc.get(int(j), 0) + (1 - s) * wt
            for j, wt in zip(jb, wb): acc[j] = acc.get(j, 0) + s * wt
            top = sorted(acc.items(), key=lambda kv: -kv[1])[:4]; tot = sum(w for _, w in top)
            jj = [k for k, _ in top] + [0] * (4 - len(top)); ww = [w / tot for _, w in top] + [0] * (4 - len(top))
            NJ.append(jj); NW.append(ww)
    UV = np.vstack([d['TEXCOORD_0'], np.tile(d['TEXCOORD_0'][pv], (NR, 1))])
    allJ = np.vstack([J4, np.array(NJ, J4.dtype)]); allW = np.vstack([W4, np.array(NW, np.float32)])
    allI = np.vstack([d['I'], tris])
    # normals: angle-weighted over the welded combined mesh
    key = np.round(allP / 1e-5).astype(np.int64); _, winv = np.unique(key, axis=0, return_inverse=True); winv = winv.ravel()
    acc = np.zeros((winv.max() + 1, 3)); fn = np.cross(allP[allI[:, 1]] - allP[allI[:, 0]], allP[allI[:, 2]] - allP[allI[:, 0]])
    for k in range(3): np.add.at(acc, winv[allI[:, k]], fn)
    Nw = acc[winv]; Nw /= np.linalg.norm(Nw, axis=1, keepdims=True) + 1e-12
    N = d['NORMAL'].astype(float).copy(); N = np.vstack([N, Nw[nv0:]])
    near = np.isin(winv[:nv0], winv[pv])                         # loop vertices: blend to the combined normal
    N[:nv0][near] = Nw[:nv0][near]
    rebuild(src, dst, {pi: {'POSITION': allP.astype(np.float32), 'NORMAL': N.astype(np.float32), 'TEXCOORD_0': UV.astype(np.float32),
                            'JOINTS_0': allJ, 'WEIGHTS_0': allW.astype(np.float32), 'indices': allI.ravel().astype(np.uint32)}})
    return n, len(newP), len(tris)
if __name__ == '__main__':
    print(build_neck(sys.argv[1], sys.argv[2]))
