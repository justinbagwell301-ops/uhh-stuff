"""Apply a welded game-space head change (V_new) to the Blender OBJ, using the exact obj->game affine
map recovered from the v18 OBJ/GLB pair (method from the Cowork v19 tools)."""
import numpy as np, sys, glb
sys.path.insert(0, '/home/user/work/py')
from headmesh import Head
from scipy.spatial import cKDTree
OBJ, GLB, VNEW, OUT = sys.argv[1:5]
lines = open(OBJ).read().split('\n')
V, VT, vidx, F, cur = [], [], [], {}, None
for i, l in enumerate(lines):
    if l.startswith('v '): vidx.append(i); V.append([float(x) for x in l.split()[1:4]])
    elif l.startswith('vt '): VT.append([float(x) for x in l.split()[1:3]])
    elif l.startswith('g '): cur = l[2:].strip(); F.setdefault(cur, [])
    elif l.startswith('f '): F[cur].append([tuple(int(t) - 1 for t in s.split('/')[:2]) for s in l.split()[1:]])
V = np.array(V); VT = np.array(VT)
J, BIN, P = glb.prims(GLB); head = Head(P)
d = P[head.pi]; gP = d['POSITION'].astype(float); gUV = d['TEXCOORD_0'].astype(float)
hm = gP[:, 1] > 1.5; gP = gP[hm]; gUV = gUV[hm]
pairs = sorted(set((v, t) for f in F['HeadLegs'] for v, t in f))
pv = np.array([p[0] for p in pairs]); puv = np.array([[VT[t][0], 1 - VT[t][1]] for _, t in pairs])
dd, j = cKDTree(gUV).query(puv, k=4); X, Y = [], []
for k in range(len(pairs)):
    ok = dd[k] < 1e-5
    if ok.sum() == 1: X.append(V[pv[k]]); Y.append(gP[j[k][ok][0]])
X = np.array(X); Y = np.array(Y)
for it in range(5):
    A = np.linalg.lstsq(np.c_[X, np.ones(len(X))], Y, rcond=None)[0]
    r = np.linalg.norm(np.c_[X, np.ones(len(X))] @ A - Y, axis=1); keep = r < max(3 * np.median(r), 1e-4); X, Y = X[keep], Y[keep]
print('affine fit on', len(X), 'pairs, residual max %.2e' % r[keep].max())
M = A[:3].T; t = A[3]; Minv = np.linalg.inv(M)
G = V @ M.T + t                                   # obj vertices in game space
D = np.load(VNEW) - head.V                        # welded head change
tree = cKDTree(head.V)
dist, idx = tree.query(G, k=8)
wt = np.exp(-(dist / 0.015) ** 2); fall = np.exp(-(dist[:, 0] / 0.03) ** 2)
disp = (wt[..., None] * D[idx]).sum(1) / (wt.sum(1, keepdims=True) + 1e-12) * fall[:, None]
disp[G[:, 1] <= 2.0] = 0
# vertices of the head skin itself: exact nearest-vertex change
hv = np.array(sorted(set(v for f in F['HeadLegs'] for v, _ in f)))
e, k1 = tree.query(G[hv]); exact = e < 1e-5; disp[hv[exact]] = D[k1[exact]]
V2 = V + disp @ Minv.T
print('moved', int((np.abs(disp).sum(1) > 1e-7).sum()), 'obj verts, max %.1f mm (game units x1000)' % (np.linalg.norm(disp, axis=1).max() * 1000), 'exact head matches', int(exact.sum()), '/', len(hv))
for k, i in enumerate(vidx):
    rest = lines[i].split()[4:]
    lines[i] = 'v %.6f %.6f %.6f' % tuple(V2[k]) + (' ' + ' '.join(rest) if rest else '')
open(OUT, 'w').write('\n'.join(lines))
