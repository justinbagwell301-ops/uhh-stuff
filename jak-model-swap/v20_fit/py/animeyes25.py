"""Animated-eye build: remove painted eyes, copy_eye_draws=1, lower lids cover the game eye, eyelid plates + lashes."""
import numpy as np, json, sys, glb, cv2
sys.path.insert(0, '/home/user/work/py'); sys.path.insert(0, '/home/user/uhh-stuff/jak-model-swap/tools')
from eyelid import raycast, boundary_loop_radius, build_plate, lash
from headmesh import Head
from eyecheck import eyeT
from eyepush import push_field, ss
from glbwrite import write
from glbrebuild2 import rebuild
from scipy.spatial import cKDTree
E = json.load(open('/home/user/uhh-stuff/jak-model-swap/tools/rip_eyes.json'))
NECKB = 6; NTH = 128
def socket_shift(head, shift):
    V = head.V.copy()
    if shift == 0: return V
    for s in (1, -1):
        c = np.array([s * 0.108, 2.48]); r = np.linalg.norm(V[:, :2] - c, axis=1)
        w = (1 - ss(r, 0.065, 0.105)) * (np.sign(V[:, 0]) == s) * ss(V[:, 2], 0.12, 0.18)
        V[:, 0] += s * shift * w
    return V
OPEN_CX=None   # if set, the PS3 opening centroid is placed at x=side*OPEN_CX instead of the socket centre
def ps3_opening(c, side, th, cy=2.490, band=0.0):
    """averaged PS3 eye opening (mirrored) placed with its centroid at (c.x, cy); returns radius per angle about c"""
    sh=np.load('/home/user/work/bake/ps3eye_shape.npy'); t0,r0=sh[:,0],sh[:,1]
    P=np.c_[np.cos(t0),np.sin(t0)]*r0[:,None]; P[:,0]*=side; P+=[side*OPEN_CX if OPEN_CX else c[0],cy]
    if band>0:   # lower the top by the dark lid band (painted on the plate instead)
        a=np.arctan2(P[:,1]-cy,(P[:,0]-(side*OPEN_CX if OPEN_CX else c[0]))*side); top=np.clip(np.sin(a),0,1)**1.5
        P[:,1]-=band*top
    d=P-c; a=np.arctan2(d[:,1],d[:,0]); r=np.hypot(*d.T); o=np.argsort(a)
    return np.interp(th,a[o],r[o],period=2*np.pi)
def socket_raise(head, shift, need_fn, L=0.035):
    """push the socket rim outward (in x,y) wherever the PS3 opening needs more room"""
    V=head.V.copy(); th=np.linspace(-np.pi,np.pi,256,endpoint=False)
    for s in (1,-1):
        c=np.array([s*(0.108+shift*0.8),2.48])
        box=lambda Q:(s*Q[:,0]>0.02)&(s*Q[:,0]<0.24)&(Q[:,1]>2.38)&(Q[:,1]<2.6)&(Q[:,2]>0.12)
        r=boundary_loop_radius(V,head.F,c,th,box)
        need=need_fn(c,s,th); D=np.maximum(0,need-r)
        D=np.convolve(np.r_[D[-8:],D,D[:8]],np.ones(17)/17,'valid'); D=np.maximum(D,np.maximum(0,need-r))
        d=V[:,:2]-c; a=np.arctan2(d[:,1],d[:,0]); rho=np.hypot(*d.T)
        rr=np.interp(a,th,r,period=2*np.pi); dd=np.interp(a,th,D,period=2*np.pi)
        m=(np.sign(V[:,0])==s)&(rho>=rr-1e-4)&(V[:,2]>0.12)&(rho<rr+L)
        f=1-ss(rho[m]-rr[m],0,L)
        V[m,:2]+= (d[m]/np.maximum(rho[m],1e-9)[:,None])*(dd[m]*f)[:,None]
        print(f'socket raise side {s:+d}: max {1000*D.max():.1f} mm')
    return V
def eye_tex(ir=0.30, col=(30, 60, 150)):
    n = 128; T = np.full((n, n, 3), 245., np.float32); yy, xx = (np.mgrid[0:n, 0:n] + 0.5) / n
    r = np.hypot(xx - 0.5, yy - 0.5); T[r < ir] = col; T[r < ir * 0.45] = (10, 10, 20)
    return T
def build(src, dst, shift=0.0, preview=None, lip=0.002, band=0.012, gen='JDJak v25 (animated game eyes)'):
    J, B, P = glb.prims(src); head = Head(P)
    names = [d['mat'] for d in P]; hi = names.index('Material__79'); H = P[hi]
    # 1. socket shift + lower-lid push (welded), applied to the head prim
    V1 = socket_shift(head, shift); head.V = V1
    V1 = socket_raise(head, shift, lambda c,s_,th_: ps3_opening(c,s_,th_)+0.005); head.V = V1
    D = push_field(head); V2 = V1.copy(); V2[:, 2] += D; head.V = V2
    X = V2[head.inv]
    N0 = H['NORMAL'].astype(float); vn0 = Head.vert_normals(head, head.V * 0 + Head(P).V); vn1 = head.vert_normals(V2)
    N = N0 + (vn1 - vn0)[head.inv]; N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    # 2. eyelid plates and lashes
    faceT = X[H['I']]; th = np.linspace(-np.pi, np.pi, NTH, endpoint=False)
    front = np.where((X[:, 2] > 0.18) & (X[:, 1] > 2.3))[0]; ft = cKDTree(X[front]); UVf = H['TEXCOORD_0'][front]
    Wf = H['WEIGHTS_0'][front]; Jf = H['JOINTS_0'][front]
    def skinuv(Q):
        d, i = ft.query(Q, k=6); w = 1 / np.maximum(d, 1e-4) ** 2
        same = np.linalg.norm(UVf[i] - UVf[i[:, :1]], axis=2) < 0.03          # only blend within the nearest UV island
        w = w * same; w /= w.sum(1, keepdims=True)
        return (UVf[i] * w[:, :, None]).sum(1)
    plates, lashes = [], []
    for s in (1, -1):
        T = eyeT(s); c = np.array([s * (0.108 + shift * 0.8), 2.48])
        box = lambda Q: (s * Q[:, 0] > 0.02) & (s * Q[:, 0] < 0.24) & (Q[:, 1] > 2.38) & (Q[:, 1] < 2.6) & (Q[:, 2] > 0.12)
        rimr = boundary_loop_radius(X, H['I'], c, th, box)
        assert rimr is not None and not np.isnan(rimr).any(), 'rim not found'
        # keep the visible opening inside the game eye: per angle, the farthest radius the eye mesh still covers
        cov = np.zeros(NTH)
        for k, a in enumerate(th):
            rs = np.linspace(0.0, 0.09, 91); q = c + np.outer(rs, [np.cos(a), np.sin(a)]); hit = ~np.isnan(raycast(T, q[:, 0], q[:, 1]))
            cov[k] = rs[np.argmin(hit)] if not hit.all() else rs[-1]
        ro = np.minimum(np.minimum(rimr - 0.0015, cov - 0.003), ps3_opening(c, s, th, band=band))
        ro = np.minimum(ro, np.convolve(np.r_[ro[-2:], ro, ro[:2]], np.ones(5) / 5, 'valid') + 0.001)
        opening = c + np.c_[np.cos(th), np.sin(th)] * ro[:, None]
        print(f'side {s:+d}: opening pulled in by up to {1000*np.max(rimr-0.0015-ro):.1f} mm to stay on the game eye')
        Vp, UVp, Fp = build_plate(T, faceT, faceT, rimr, c, opening, s, skinuv, lip=lip, n=NTH)
        nrow = len(Vp) // NTH; tt = np.repeat([0, 0, 0.08, 0.2, 0.4, 0.6, 0.8, 0.92, 1.0][:nrow], NTH)
        Jp = np.zeros((len(Vp), 4), np.uint8); Wp = np.zeros((len(Vp), 4), np.float32); Jp[:, 0] = NECKB; Wp[:, 0] = 1
        outer = tt >= 0.6; _, k = ft.query(Vp[outer]); Jp[outer] = Jf[k]; Wp[outer] = Wf[k]
        plates.append((Vp, UVp, Fp, Jp, Wp))
        row0 = Vp[NTH:2 * NTH]
        Vl, UVl, Fl = lash(row0, c, th, s, [0.746, 0.945]); Jl = np.zeros((len(Vl), 4), np.uint8); Jl[:, 0] = NECKB; Wl = np.zeros((len(Vl), 4), np.float32); Wl[:, 0] = 1
        lashes.append((Vl, UVl, Fl, Jl, Wl))
    def merge(parts):
        o = 0; Vs, UVs, Fs, Js, Ws = [], [], [], [], []
        for V_, UV_, F_, J_, W_ in parts: Vs.append(V_); UVs.append(UV_); Fs.append(F_ + o); Js.append(J_); Ws.append(W_); o += len(V_)
        return np.vstack(Vs), np.vstack(UVs), np.vstack(Fs), np.vstack(Js), np.vstack(Ws)
    def normals(V_, F_):
        n = np.zeros_like(V_); fn = np.cross(V_[F_[:, 1]] - V_[F_[:, 0]], V_[F_[:, 2]] - V_[F_[:, 0]])
        for q in range(3): np.add.at(n, F_[:, q], fn)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        if (n[:, 2] < 0).mean() > 0.5: n = -n
        return n
    pl = merge(plates); la = merge(lashes)
    # write head changes first (same counts), then rebuild with new eye parts in the painted-eye primitives
    write(src, '/tmp/ae_head.glb', {hi: X}, {hi: N})
    i74 = names.index('Material__74'); i75 = names.index('Material__75')
    upd = {i74: dict(POSITION=pl[0].astype(np.float32), NORMAL=normals(pl[0], pl[2]).astype(np.float32), TEXCOORD_0=pl[1].astype(np.float32), JOINTS_0=pl[3], WEIGHTS_0=pl[4], indices=pl[2].ravel().astype(np.uint32)),
           i75: dict(POSITION=la[0].astype(np.float32), NORMAL=normals(la[0], la[2]).astype(np.float32), TEXCOORD_0=la[1].astype(np.float32), JOINTS_0=la[3], WEIGHTS_0=la[4], indices=la[2].ravel().astype(np.uint32))}
    def edit(Jj):
        mats = Jj['materials']; mi = {m['name']: k for k, m in enumerate(mats)}
        em = json.loads(json.dumps(mats[mi['Material__79']])); em['name'] = 'EyeMask'; mats.append(em)
        el = json.loads(json.dumps(mats[mi['Material__64']])); el['name'] = 'EyeLash'; mats.append(el)
        prs = Jj['meshes'][0]['primitives']; prs[i74]['material'] = len(mats) - 2; prs[i75]['material'] = len(mats) - 1
        ex = Jj['nodes'][0].setdefault('extras', {}); ex['copy_eye_draws'] = 1
        Jj['asset']['generator'] = gen
    rebuild('/tmp/ae_head.glb', dst, upd, edit)
    if preview:
        # stand-in for the game's eyes so the previews show what the game will draw (NOT for the game)
        J2, B2, P2 = glb.prims(dst); n2 = [d['mat'] for d in P2]
        eL = E['rip_jak.glb:programmer_eye_left']; eR = E['rip_jak.glb:programmer_eye_right']
        Pe = np.vstack([eL['P'], eR['P']]); UVe = np.vstack([eL['UV'], eR['UV']]); Ie = np.vstack([np.array(eL['I']).reshape(-1, 3), np.array(eR['I']).reshape(-1, 3) + len(eL['P'])])
        Je = np.zeros((len(Pe), 4), np.uint8); Je[:, 0] = NECKB; We = np.zeros((len(Pe), 4), np.float32); We[:, 0] = 1
        # preview only: put the stand-in eyes in the small pouch primitive (Material__73) and give it an eye texture
        ip = n2.index('Material__73')
        img = cv2.imencode('.png', eye_tex().astype(np.uint8)[:, :, ::-1])[1].tobytes()
        Jt, _ = glb.read(dst); m73 = [m for m in Jt['materials'] if m['name'] == 'Material__73'][0]
        img_idx = Jt['textures'][m73['pbrMetallicRoughness']['baseColorTexture']['index']]['source']
        rebuild(dst, preview, {ip: dict(POSITION=Pe.astype(np.float32), NORMAL=np.tile([0, 0, 1.0], (len(Pe), 1)).astype(np.float32), TEXCOORD_0=UVe.astype(np.float32), JOINTS_0=Je, WEIGHTS_0=We, indices=Ie.ravel().astype(np.uint32))}, images={img_idx: img})
if __name__ == '__main__':
    build(sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else None, band=float(sys.argv[5]) if len(sys.argv) > 5 else 0.012)
