import numpy as np, json, sys
sys.path.insert(0, '/home/user/work/py')
import cam
from model import Model
from refine import video_dt
from refine2 import fit, yaw_starts
M = Model('/home/user/work/v18.glb')
P0 = json.load(open('/home/user/work/trk/poses_r2.json'))
start = '46'; f = P0[start]['f']
out = {start: {'R': np.array(P0[start]['R']), 't': np.array(P0[start]['t']), 'f': f, 'cost': 2.56}}
def run(seq):
    prev = start; prevprev = None
    for n in seq:
        fr = str(n); D = video_dt(fr)[0]
        R = out[prev]['R']; t = out[prev]['t']
        R2, t2, c = fit(M, fr, R, t, f, iters=2, D=D, verbose=False)
        if c > 4.0:
            cands = [(c, R2, t2)]
            for d, Rs, ts in yaw_starts(R, t, [-25, -12, 12, 25]):
                Rr, tr, cc = fit(M, fr, Rs, ts, f, iters=2, D=D, verbose=False); cands.append((cc, Rr, tr))
            c, R2, t2 = min(cands, key=lambda z: z[0])
        out[fr] = {'R': R2, 't': t2, 'f': f, 'cost': c}
        print(fr, round(c, 2), flush=True)
        prev = fr
        json.dump({k: {'R': np.asarray(v['R']).tolist(), 't': np.asarray(v['t']).tolist(), 'f': v['f'], 'cost': float(v['cost']), 'W': cam.W, 'H': cam.H} for k, v in out.items()},
                  open('/home/user/work/trk/track.json', 'w'))
run(range(47, 136))
run(range(45, 0, -1))
print('DONE')
