"""Fit neck tube shape (width, depth, front/back offset) to the traced video neck outlines."""
import numpy as np, json, sys, os
sys.path.insert(0, '/home/user/work/py')
from neck import build_neck
from scipy.optimize import minimize
import subprocess
def score(p):
    a, b, z0 = p
    build_neck('/home/user/work/v19.glb', '/tmp/nf.glb', a=a, b=b, z0=z0)
    import glb, collar2
    from glbwrite import write
    from posed import arms_down
    J, B, P = glb.prims('/tmp/nf.glb'); collar2.CAP = 2.30; npos, *_ = collar2.reshape(P, 2.235, -0.45); write('/tmp/nf.glb', '/tmp/nf2.glb', npos)
    arms_down('/tmp/nf2.glb', '/tmp/nf3.glb', 45)
    out = subprocess.run(['python3', '/home/user/work/py/neckeval.py', '/tmp/nf3.glb'], capture_output=True, text=True).stdout
    return float(out.strip().split()[-1])
if __name__ == '__main__':
    import itertools
    for a, b, z0 in itertools.product([0.072, 0.078], [0.070, 0.080], [0.02, 0.04, 0.06]):
        print([a, b, z0], '%.3f' % score([a, b, z0]), flush=True)
