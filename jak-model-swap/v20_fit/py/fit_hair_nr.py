import numpy as np, json, sys
sys.path.insert(0, '/home/user/work/py')
from pdeform import run, write_new, ss
src, dst = sys.argv[1], sys.argv[2]; sigma = float(sys.argv[3]); lam = float(sys.argv[4])
tr = json.load(open('/home/user/work/trk/hair_traces2.json'))
wfn = lambda X, m: ss(X[:, 1], 2.58, 2.72)
newV, a, hist, M = run(src, ('Material__0', 'Material__1'), wfn, tr, sigma=sigma, n=40, iters=8, lam=lam, lam_d=lam * 2, tag='hair')
write_new(src, dst, newV)
print('max move', max(np.linalg.norm(newV[i] - M.Vp[i], axis=1).max() for i in newV))
