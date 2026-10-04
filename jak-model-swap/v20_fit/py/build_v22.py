"""v20 -> v22: slim neck, per-sector video-measured collar, fitted hair and ears."""
import numpy as np, sys, json, glb, os
sys.path.insert(0, '/home/user/work/py')
from neck import build_neck
from glbwrite import write
from partfit import hair_tf
import collar4
def run(src, dst, sectors, hair, ear, tmp='/tmp/b22'):
    build_neck(src, tmp + '_a.glb', a=0.075, b=0.080, z0=0.04)
    collar4.apply(tmp + '_a.glb', tmp + '_b.glb', sectors)
    J, B, P = glb.prims(tmp + '_b.glb'); newpos = {}
    for i, d in enumerate(P):
        if d['mat'] in ('Material__0', 'Material__1'): newpos[i] = hair_tf(d['POSITION'].astype(float), hair)
    write(tmp + '_b.glb', tmp + '_c.glb', newpos)
    os.environ['EAR_FRAMES'] = '46'; sys.argv = ['earfit2.py', tmp + '_c.glb']
    import earfit2 as E
    from pdeform import write_new
    write_new(tmp + '_c.glb', dst, {E.pi: E.ear_tf(E.V0, E.WE, ear)})
if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2], sys.argv[3], json.load(open(sys.argv[4]))['p'], json.load(open(sys.argv[5]))['p'])
