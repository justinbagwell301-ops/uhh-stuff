"""Per-frame check: how close the model's lower-face outline lies to same-direction edges in the video."""
import numpy as np, json, sys, cv2, glb
sys.path.insert(0, '/home/user/work/py')
import cam
from headmesh import Head
from scene import Scene
from fit4 import Samples
from fit5 import lipzone
from fit6 import sample_normals
from fit7 import maps
from fit8 import weights8
SC = 0.5
def video_bins(fr, nb=4):
    v = cv2.resize(cv2.imread(f'/home/user/work/fr/f_{int(fr):03d}.png'), None, fx=SC, fy=SC, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(cv2.cvtColor(v, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    e = cv2.Canny(g, 30, 80) > 0
    gx = cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 1, 0); gy = cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 0, 1)
    ang = (np.degrees(np.arctan2(gy, gx)) % 180)
    DT = []
    for b in range(nb):
        c = b * 180 / nb; d = np.abs((ang - c + 90) % 180 - 90)
        m = e & (d <= 180 / nb * 0.75)
        DT.append(cv2.distanceTransform((~m).astype(np.uint8) * 255, cv2.DIST_L2, 5))
    return np.stack(DT)
def score(S, smp, wfit, head, V, R, t, f, DT, tau=8.0, nb=4):
    pts, _ = S.points(V); nrm = sample_normals(S, head, V, len(pts))
    M, bf = maps(pts, nrm, smp, wfit, R, t, f)
    ys, xs = np.nonzero(M['sil']); pid = bf[ys, xs]
    if len(pid) < 10: return np.nan, 0
    n2 = (nrm[pid] @ R.T)[:, :2]; ang = np.degrees(np.arctan2(n2[:, 1], n2[:, 0])) % 180
    b = np.round(ang / (180 / nb)).astype(int) % nb
    d = DT[b, ys, xs]
    return float(np.mean(np.minimum(d, tau))), len(pid)
if __name__ == '__main__':
    track = json.load(open(sys.argv[1])); out = sys.argv[2]; glbs = sys.argv[3:]
    J, BIN, P = glb.prims('/home/user/work/v18.glb'); head = Head(P)
    eyes = np.vstack([d['POSITION'] for d in P if d['mat'] in ('Material__74', 'Material__75')])
    w = weights8(head.V, eyes, (2.02, 2.20)); S = Scene(P, head); smp = Samples(S, head, w)
    wfit = np.where(lipzone(smp.rest), 0, smp.w)
    Vs = []
    for g in glbs:
        Jg, Bg, Pg = glb.prims(g); Xg = Pg[head.pi]['POSITION'].astype(float); Vg = np.zeros_like(head.V); Vg[head.inv] = Xg; Vs.append(Vg)
    res = {}
    for fr in sorted(track, key=int):
        p = track[fr]; R = np.array(p['R']); t = np.array(p['t']); f = p['f']
        DT = video_bins(fr)
        res[fr] = [score(S, smp, wfit, head, V, R, t, f, DT) for V in Vs]
        print(fr, ' '.join(f'{s:.2f}/{n}' for s, n in res[fr]), flush=True)
    json.dump(res, open(out, 'w'))
