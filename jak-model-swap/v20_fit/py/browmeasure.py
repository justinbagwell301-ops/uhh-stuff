import numpy as np, json, sys, cv2, glb
sys.path.insert(0, '/home/user/work/py')
import cam
T = json.load(open('/home/user/work/trk/track_final.json'))
J, B, P = glb.prims(sys.argv[1]); X = [d for d in P if d['mat'] == 'Material__76'][0]['POSITION'].astype(float); X = X[X[:, 1] > 2.45]
frames = [k for k in T if 37 <= int(k) <= 54 or 98 <= int(k) <= 115]
res = []
for fr in sorted(frames, key=int):
    po = T[fr]; R = np.array(po['R']); t = np.array(po['t']); f = po['f']
    img = cv2.imread(f'/home/user/work/fr/f_{int(fr):03d}.png'); hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    green = ((hsv[..., 0] > 35) & (hsv[..., 0] < 90) & (hsv[..., 1] > 60) & (hsv[..., 2] > 25) & (hsv[..., 2] < 170)).astype(np.uint8)
    out = []
    for side in (1, -1):
        Xs = X[np.sign(X[:, 0]) == side]; uv, _ = cam.proj(Xs, R, t, f)
        x0, y0 = uv.min(0).astype(int) - 40; x1, y1 = uv.max(0).astype(int) + 40
        win = green[y0:y1, x0:x1]; n, cc, st, cen = cv2.connectedComponentsWithStats(win)
        if n < 2: continue
        k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA]); m = cc == k
        ys, xs = np.nonzero(m); xs = xs + x0; ys = ys + y0
        # model extents
        mu = uv; out.append(dict(side=side, vid_w=xs.max() - xs.min(), mod_w=mu[:, 0].max() - mu[:, 0].min(),
                                vid_h=np.median([ys[xs == c].max() - ys[xs == c].min() for c in np.unique(xs)]),
                                mod_cy=mu[:, 1].mean(), vid_cy=ys.mean(), vid_x=(xs.min(), xs.max()), mod_x=(mu[:, 0].min(), mu[:, 0].max()),
                                vid_slope=np.polyfit(xs, ys, 1)[0], mod_slope=np.polyfit(mu[:, 0], mu[:, 1], 1)[0]))
    for o in out: res.append(o)
    if out: print(fr, ' | '.join(f"side {o['side']:+d}: width vid {o['vid_w']:.0f} mod {o['mod_w']:.0f}  thick vid {o['vid_h']:.0f}  y vid {o['vid_cy']:.0f} mod {o['mod_cy']:.0f}  x vid {o['vid_x']} mod ({o['mod_x'][0]:.0f},{o['mod_x'][1]:.0f})" for o in out))
r = res
import numpy as _n
for sd in (1,-1):
    rr=[o for o in r if o['side']==sd]; print('side',sd,'slope vid',_n.median([o['vid_slope'] for o in rr]).round(3),'mod',_n.median([o['mod_slope'] for o in rr]).round(3), 'inner gap vid-mod', _n.median([(o['vid_x'][0]-o['mod_x'][0]) if sd==1 else (o['vid_x'][1]-o['mod_x'][1]) for o in rr]).round(1))
print('MEDIAN width ratio video/model', np.median([o['vid_w'] / o['mod_w'] for o in r]).round(3), ' vertical offset (vid - mod) px', np.median([o['vid_cy'] - o['mod_cy'] for o in r]).round(1), ' video thickness px', np.median([o['vid_h'] for o in r]))
