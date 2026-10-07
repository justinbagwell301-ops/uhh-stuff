"""v20 -> v21: neck, video-fitted collar, hair and ears (all fitted against the PS3 launcher video)."""
import numpy as np, sys, json, glb, os, subprocess
sys.path.insert(0, '/home/user/work/py'); sys.path.insert(0, '/home/user/uhh-stuff/jak-model-swap/tools')
from neck import build_neck
from glbwrite import write
import collar2
from partfit import hair_tf
def run(src, dst, collar=(2.235, -0.45, 2.30), hair=None, ear=None, tmp='/tmp/b21'):
    build_neck(src, tmp + '_a.glb')
    J, B, P = glb.prims(tmp + '_a.glb'); collar2.CAP = collar[2]
    newpos, *_ = collar2.reshape(P, collar[0], collar[1]); write(tmp + '_a.glb', tmp + '_b.glb', newpos)
    J, B, P = glb.prims(tmp + '_b.glb'); newpos = {}
    if hair is not None:
        for i, d in enumerate(P):
            if d['mat'] in ('Material__0', 'Material__1'): newpos[i] = hair_tf(d['POSITION'].astype(float), hair)
        write(tmp + '_b.glb', tmp + '_c.glb', newpos)
    else: os.replace(tmp + '_b.glb', tmp + '_c.glb')
    if ear is not None:
        os.environ['EAR_FRAMES'] = '46'
        sys.argv = ['earfit2.py', tmp + '_c.glb']
        import earfit2 as E
        from pdeform import write_new
        V = E.ear_tf(E.V0, E.WE, ear); write_new(tmp + '_c.glb', dst, {E.pi: V})
    else: os.replace(tmp + '_c.glb', dst)
if __name__ == '__main__':
    hair = json.load(open(sys.argv[3]))['p'] if len(sys.argv) > 3 and sys.argv[3] != '-' else None
    ear = json.load(open(sys.argv[4]))['p'] if len(sys.argv) > 4 and sys.argv[4] != '-' else None
    run(sys.argv[1], sys.argv[2], hair=hair, ear=ear)
