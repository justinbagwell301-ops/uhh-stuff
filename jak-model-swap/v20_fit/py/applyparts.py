import numpy as np, sys, json, glb
sys.path.insert(0, '/home/user/work/py')
from partfit import hair_tf, ear_tf, ear_weight
from glbwrite import write
def apply(src, dst, hair=None, ear=None):
    J, B, P = glb.prims(src); newpos = {}
    for i, d in enumerate(P):
        X = d['POSITION'].astype(float); Y = None
        if hair is not None and d['mat'] in ('Material__0', 'Material__1'): Y = hair_tf(X, hair)
        if ear is not None and d['mat'] == 'Material__79':
            w = ear_weight(X); m = w > 0; Y = X.copy(); Y[m] = ear_tf(X[m], ear, w[m])
        if Y is not None: newpos[i] = Y
    write(src, dst, newpos)
if __name__ == '__main__':
    src, dst = sys.argv[1], sys.argv[2]
    hair = json.load(open(sys.argv[3]))['p'] if sys.argv[3] != '-' else None
    ear = json.load(open(sys.argv[4]))['p'] if len(sys.argv) > 4 and sys.argv[4] != '-' else None
    apply(src, dst, hair, ear)
