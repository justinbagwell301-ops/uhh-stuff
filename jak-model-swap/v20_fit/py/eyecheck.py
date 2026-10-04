import numpy as np, json, sys, glb
sys.path.insert(0, '/home/user/work/py'); sys.path.insert(0, '/home/user/uhh-stuff/jak-model-swap/tools')
from eyelid import raycast, boundary_loop_radius
E = json.load(open('/home/user/uhh-stuff/jak-model-swap/tools/rip_eyes.json'))
def eyeT(side):
    e = E['rip_jak.glb:programmer_eye_left' if side > 0 else 'rip_jak.glb:programmer_eye_right']
    P = np.array(e['P']); I = np.array(e['I']).reshape(-1, 3); return P[I]
def analyse(path, verbose=True):
    J, B, P = glb.prims(path); H = [d for d in P if d['mat'] == 'Material__79'][0]
    faceT = H['POSITION'].astype(float)[H['I']]
    th = np.linspace(-np.pi, np.pi, 96, endpoint=False); out = {}
    for s in (1, -1):
        T = eyeT(s); c = np.array([s * 0.108, 2.48])
        box = lambda Q: (s * Q[:, 0] > 0.02) & (s * Q[:, 0] < 0.22) & (Q[:, 1] > 2.38) & (Q[:, 1] < 2.6) & (Q[:, 2] > 0.12)
        r = boundary_loop_radius(H['POSITION'].astype(float), H['I'], c, th, box)
        rim = c + np.c_[np.cos(th), np.sin(th)] * r[:, None]
        # rim z from face triangles just outside the rim
        rz = raycast(faceT, rim[:, 0] + np.cos(th) * 0.002, rim[:, 1] + np.sin(th) * 0.002)
        ez_rim = raycast(T, rim[:, 0], rim[:, 1])
        # coverage: points inside the hole
        miss = 0; tot = 0; depth = []
        for f in (0.98, 0.9, 0.7, 0.5, 0.3, 0.1):
            q = c + (rim - c) * f; ez = raycast(T, q[:, 0], q[:, 1]); tot += len(q); miss += np.isnan(ez).sum()
        # poke-through: ring outside the rim
        poke = []
        for dr in (0.003, 0.008, 0.015, 0.025):
            q = rim + np.c_[np.cos(th), np.sin(th)] * dr; ez = raycast(T, q[:, 0], q[:, 1]); fz = raycast(faceT, q[:, 0], q[:, 1])
            m = ~np.isnan(ez) & ~np.isnan(fz); poke.append(np.sum(m & (ez > fz)))
        gap = rz - ez_rim
        out[s] = dict(rim_r=r, gap=gap, miss=miss, tot=tot, poke=poke, rim=rim, rz=rz, ez_rim=ez_rim)
        if verbose:
            print(f'side {s:+d}: hole radius {np.nanmin(r):.3f}-{np.nanmax(r):.3f}; eye misses {miss}/{tot} points inside the hole; '
                  f'rim in front of eye by {np.nanmin(gap)*1000:.1f}..{np.nanmax(gap)*1000:.1f} mm (median {np.nanmedian(gap)*1000:.1f}); '
                  f'eye pokes through face just outside rim at {poke} of {len(th)} points (rings 3/8/15/25 mm); rim angles with no eye behind: {np.isnan(ez_rim).sum()}')
    return out
if __name__ == '__main__':
    analyse(sys.argv[1])
