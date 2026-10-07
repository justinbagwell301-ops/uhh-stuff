import numpy as np, json, sys, cv2, glb
sys.path.insert(0, '/home/user/work/py')
import cam
from headmesh import Head
from scene import Scene
T = json.load(open('/home/user/work/trk/track_final.json'))
J, B, P = glb.prims('/home/user/work/v23.glb')
def sample(mat, region, frames, step=7):
    d = [x for x in P if x['mat'] == mat][0]; X = d['POSITION'].astype(float); UV = d['TEXCOORD_0']; Nn = d['NORMAL'].astype(float)
    tex = glb.image(J, B, mat); th, tw = tex.shape[:2]
    sel = np.where(region(X))[0][::step]
    head = Head(P); S = Scene(P, head); pts, _ = S.points()
    vid, txc = [], []
    for fr in frames:
        po = T[fr]; R = np.array(po['R']); t = np.array(po['t']); f = po['f']; W, H = 2172, 1744
        Xc = pts @ R.T + t; z = Xc[:, 2]; u = np.round(f * Xc[:, 0] / z + W / 2).astype(int); v = np.round(f * Xc[:, 1] / z + H / 2).astype(int)
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (z > 0); D = np.full(W * H, np.inf); np.minimum.at(D, v[ok] * W + u[ok], z[ok]); D = D.reshape(H, W)
        img = cv2.imread(f'/home/user/work/fr/f_{int(fr):03d}.png')
        uv, zz = cam.proj(X[sel], R, t, f); ui = np.round(uv).astype(int)
        cpos = -R.T @ t; facing = np.einsum('ij,ij->i', Nn[sel], cpos - X[sel]) / np.linalg.norm(cpos - X[sel], axis=1) > 0.7
        inb = (ui[:, 0] >= 2) & (ui[:, 0] < W - 2) & (ui[:, 1] >= 2) & (ui[:, 1] < H - 2)
        vis = inb.copy(); vis[inb] = zz[inb] <= D[ui[inb, 1], ui[inb, 0]] + 0.01
        m = vis & facing
        vid.append(img[ui[m, 1], ui[m, 0]].astype(float))
        tu = UV[sel[m]]; txc.append(tex[(np.clip(tu[:, 1], 0, .999) * th).astype(int), (np.clip(tu[:, 0], 0, .999) * tw).astype(int)].astype(float))
    return np.vstack(vid), np.vstack(txc)
if __name__ == '__main__':
    fronts = [k for k in T if 37 <= int(k) <= 54 or 98 <= int(k) <= 115][::3]
    cheeks = lambda X: (np.abs(X[:, 0]) > 0.05) & (np.abs(X[:, 0]) < 0.17) & (X[:, 1] > 2.30) & (X[:, 1] < 2.42) & (X[:, 2] > 0.18)
    forehead = lambda X: (np.abs(X[:, 0]) < 0.10) & (X[:, 1] > 2.55) & (X[:, 1] < 2.62) & (X[:, 2] > 0.25)
    for name, reg in (('cheeks', cheeks), ('forehead', forehead)):
        v, t = sample('Material__79', reg, fronts)
        hv = cv2.cvtColor(np.median(v, 0)[None, None].astype(np.uint8), cv2.COLOR_BGR2HSV)[0, 0]; ht = cv2.cvtColor(np.median(t, 0)[None, None].astype(np.uint8), cv2.COLOR_BGR2HSV)[0, 0]
        print(f'{name}: n={len(v)}  video BGR {np.median(v,0).astype(int)} HSV {hv}   texture BGR {np.median(t,0).astype(int)} HSV {ht}')
