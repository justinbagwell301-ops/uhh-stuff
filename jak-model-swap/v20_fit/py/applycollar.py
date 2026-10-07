import numpy as np, sys, json, glb
sys.path.insert(0, '/home/user/work/py')
from fitcollar import deform_collar, BLUE
from glbwrite import write
src, dst = sys.argv[1], sys.argv[2]; p = [float(x) for x in sys.argv[3].split(',')]
J, B, P = glb.prims(src); newpos = {}
for i, d in enumerate(P):
    if d['mat'] in BLUE: newpos[i] = deform_collar(d['POSITION'].astype(float), p)
write(src, dst, newpos)
