import numpy as np, json, cv2, sys, glb
sys.path.insert(0, '/home/user/work/py')
import cam
from headmesh import Head
from scene import Scene
from contour import weights, SC
from solve import jac
from fitshape2 import controls, Field
from fitshape3 import smooth_rows
from scipy.ndimage import maximum_filter
KP = json.load(open('/home/user/work/trk/keyposes.json')); TR = json.load(open('/home/user/work/trk/traces.json'))
class Samples:
    """scene samples with rest positions and interpolated freedom weight for the head mesh."""
    def __init__(self, S, head, w):
        self.S = S; self.head = head
        self.rest, self.lab = S.points(head.V)
        ws = []
        for g in S.groups:
            if g['i'] == head.pi:
                I = g['I']; ti = g['ti']; u = g['u']; v = g['v']
                ws.append(w[I[ti, 0]] * (1 - u - v) + w[I[ti, 1]] * u + w[I[ti, 2]] * v)
            else: ws.append(np.zeros(len(g['ti'])))
        self.w = np.concatenate(ws); self.ishead = self.w > 0  # noqa
def render_ids(pts, R, t, f, W, H):
    Xc = pts @ R.T + t; z = Xc[:, 2]; fs = f * SC
    u = np.round(fs * Xc[:, 0] / z + cam.W / 2 * SC).astype(np.int64); v = np.round(fs * Xc[:, 1] / z + cam.H / 2 * SC).astype(np.int64)
    ok = np.where((u >= 0) & (u < W) & (v >= 0) & (v < H) & (z > 0))[0]
    idx = v[ok] * W + u[ok]; order = np.argsort(-z[ok])
    buf = np.full(W * H, -1, np.int64); buf[idx[order]] = ok[order]; buf = buf.reshape(H, W)
    dep = np.where(buf >= 0, z[np.maximum(buf, 0)], np.inf)
    return buf, dep
def outline_map(buf, dep, sw, lab, wmin=0.15, jump=0.025):
    far = maximum_filter(np.where(np.isfinite(dep), dep, 1e9), size=5)
    near_ok = (buf >= 0)
    bi = np.maximum(buf, 0)
    m = near_ok & (lab[bi] == 1) & (sw[bi] > wmin) & (far - dep > jump)
    return m
def trace_obs(fr, cur, smp, F, Vsize=(1086, 872), smax=18):
    po = KP[fr]; R = np.array(po['R']); t = np.array(po['t']); f = po['f']; W, H = Vsize
    buf, dep = render_ids(cur, R, t, f, W, H)
    om = outline_map(buf, dep, smp.w, smp.lab)
    poly = np.array(TR[fr]['pts'], float) * SC
    # resample polyline every 1.5 px
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1); L = np.concatenate([[0], np.cumsum(seg)])
    s = np.arange(0, L[-1], 1.5); P2 = np.stack([np.interp(s, L, poly[:, 0]), np.interp(s, L, poly[:, 1])], 1)
    T = np.gradient(P2, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
    Nn = np.stack([T[:, 1], -T[:, 0]], 1)
    hc, _ = cam.proj(np.array([[0, 2.42, 0.1]]), R, t, f * SC, cam.W / 2 * SC, cam.H / 2 * SC)
    flip = np.einsum('ij,ij->i', Nn, P2 - hc) < 0; Nn[flip] *= -1          # outward = away from head centre
    out = []
    steps = np.arange(-smax, smax + 0.5, 0.5); order = np.argsort(np.abs(steps)); steps = steps[order]
    for q, n in zip(P2, Nn):
        hit = None
        for st in steps:
            x, y = np.round(q + st * n).astype(int)
            if 0 <= x < W and 0 <= y < H and om[y, x]: hit = (st, buf[y, x]); break
        if hit is None: continue
        st, pid = hit
        out.append((pid, n, -st))           # model outline point must move by -st along n to reach the trace
    return out, R, t, f, om
def build_rows(fr, obs, R, t, f, cur, smp, F, conf):
    if not obs: return None, None
    pid = np.array([o[0] for o in obs]); n = np.array([o[1] for o in obs]); d = np.array([o[2] for o in obs])
    J = jac(cur[pid], R, t, f); g = np.einsum('ki,kij->kj', n, J)
    B = F.basis(smp.rest[pid], smp.w[pid])
    return np.einsum('kj,kjm->km', g, B) * conf, d * conf
if __name__ == '__main__':
    iters = int(sys.argv[1]); sigma = float(sys.argv[2]); lam = float(sys.argv[3]); lam_d = float(sys.argv[4]); tag = sys.argv[5]
    J_, BIN, P = glb.prims('/home/user/work/v18.glb'); head = Head(P)
    eyes = np.vstack([d['POSITION'] for d in P if d['mat'] in ('Material__74', 'Material__75')])
    V0 = head.V.copy(); w = weights(V0, eyes); S = Scene(P, head); smp = Samples(S, head, w)
    cs, cm = controls(V0, w); F = Field(V0, w, cs, cm, sigma); B0 = F.basis(V0, w); Sm = smooth_rows(F, lam_d)
    Bs = F.basis(smp.rest[smp.w > 0], smp.w[smp.w > 0]); hs = np.where(smp.w > 0)[0]
    a = np.zeros(F.K)
    for it in range(iters):
        cur = smp.rest.copy(); cur[hs] += Bs @ a
        A_, b_ = [], []; rep = []
        for fr in TR:
            obs, R, t, f, om = trace_obs(fr, cur, smp, F)
            A, b = build_rows(fr, obs, R, t, f, cur, smp, F, TR[fr]['conf'])
            if A is None: rep.append(f'{fr}:0'); continue
            A_.append(A); b_.append(b); rep.append(f'{fr}:{len(b)}/{np.median(np.abs(b/TR[fr]["conf"])):.1f}')
        A = np.vstack(A_); b = np.concatenate(b_)
        print('iter', it, ' '.join(rep), 'rms', np.sqrt(np.mean(b ** 2)).round(2), flush=True)
        Af = np.vstack([A, lam * np.eye(F.K), Sm]); bf = np.concatenate([b + A @ a, np.zeros(F.K), np.zeros(len(Sm))])
        a_new = np.linalg.lstsq(Af, bf, rcond=None)[0]; a = a + 0.8 * (a_new - a)
        print('   max |d|', np.linalg.norm(B0 @ a, axis=1).max().round(4), flush=True)
        np.save(f'/home/user/work/trk/a_{tag}.npy', a); np.save(f'/home/user/work/trk/V_{tag}.npy', V0 + B0 @ a)
