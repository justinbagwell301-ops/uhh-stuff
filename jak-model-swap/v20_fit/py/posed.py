import numpy as np, sys, glb
sys.path.insert(0, '/home/user/work/py'); sys.path.insert(0, '/home/user/uhh-stuff/jak-model-swap/tools')
import skel
from glbwrite import write
def arms_down(src, dst, deg=60, fwd=10):
    rots = {'Lshould': skel.R((0, 0, 1), -deg * 0.35) , 'Larm': skel.R((0, 0, 1), -deg * 0.65) @ skel.R((0, 1, 0), -fwd),
            'Rshould': skel.R((0, 0, 1), deg * 0.35), 'Rarm': skel.R((0, 0, 1), deg * 0.65) @ skel.R((0, 1, 0), fwd)}
    G = skel.globals_(rots); J, B, P = glb.prims(src)
    write(src, dst, {i: skel.apply(d['POSITION'].astype(float), d['JOINTS_0'], d['WEIGHTS_0'], G) for i, d in enumerate(P)})
if __name__ == '__main__':
    arms_down(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 60)
