import numpy as np, glb
def landmarks(path):
    J, BIN, P = glb.prims(path); by = {d['mat']: d for d in P}
    hl = by['Material__79']['POSITION']; L = {}
    for nm, mat in (('eyeR', 'Material__75'), ('eyeL', 'Material__74')):
        X = by[mat]['POSITION']; L[nm] = X[X[:, 2] > X[:, 2].max() - 0.03].mean(0)
    L['lensR'] = by['Material__57']['POSITION'].mean(0)
    L['gogL'] = by['Material__56']['POSITION'].mean(0)
    g = by['Material__55']['POSITION']; L['bridge'] = g[np.abs(g[:, 0]) < 0.035].mean(0)
    mid = hl[(np.abs(hl[:, 0]) < 0.01) & (hl[:, 1] > 2.33) & (hl[:, 1] < 2.47)]
    L['nose'] = mid[mid[:, 2].argmax()]
    L['earL'] = hl[hl[:, 0].argmax()]; L['earR'] = hl[hl[:, 0].argmin()]
    b = by['Material__77']['POSITION']
    L['earringL'] = b[b[:, 0] > 0].mean(0); L['earringR'] = b[b[:, 0] < 0].mean(0)
    return L
