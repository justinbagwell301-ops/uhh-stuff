import numpy as np, json, sys, glob
sys.path.insert(0, '/home/user/work/py')
import cam
from model import Model
from lm3d import landmarks
from track2 import fit
from refine2 import yaw_starts
T = {}
T = json.load(open('/home/user/work/trk/track_merged.json'))
run = [int(x) for x in sys.argv[1].split(',')]; tag = sys.argv[2]
M = Model('/home/user/work/v18.glb'); L3 = landmarks('/home/user/work/v18.glb')
X3 = np.array([L3[k] for k in ('eyeR', 'eyeL', 'nose', 'lensR', 'gogL', 'earringR', 'earringL')])
def P(k): return np.array(T[str(k)]['R']), np.array(T[str(k)]['t'])
def try_from(fr, R0, t0):
    best = None
    for d, Rs, ts in yaw_starts(R0, t0, [0, -10, 10]):
        R, t, c, n = fit(M, X3, str(fr), Rs, ts)
        if best is None or c < best[2]: best = (R, t, c, n)
    return best
res = {}
for direction in (1, -1):
    seq = run if direction == 1 else run[::-1]
    prev = seq[0] - direction
    if str(prev) not in T or T[str(prev)]['edge'] > 7: continue
    R0, t0 = P(prev)
    for fr in seq:
        R, t, c, n = try_from(fr, R0, t0)
        if str(fr) not in res or c < res[str(fr)]['edge']:
            res[str(fr)] = {'R': R.tolist(), 't': t.tolist(), 'f': 6000., 'W': cam.W, 'H': cam.H, 'edge': c, 'n': n, 'anchor': False, 'dir': direction}
        print(tag, fr, direction, round(c, 2), flush=True)
        R0, t0 = R, t
json.dump(res, open(f'/home/user/work/trk/track3_{tag}.json', 'w'))
