import numpy as np, json, sys, cv2
sys.argv = [sys.argv[0], sys.argv[1]] + sys.argv[2:]
import earfit2 as E
p = json.loads(sys.argv[2]); out = sys.argv[3]
V = E.ear_tf(E.V0, E.WE, p); pts = E.M.points({E.pi: V}); tiles = []
for fr, (tp, tip) in E.TRS.items():
    L, R, t, fs = E.render(pts, fr)
    v = cv2.resize(cv2.imread(f'/home/user/work/fr/f_{int(fr):03d}.png'), None, fx=0.5, fy=0.5)
    o = (v * 0.6).astype(np.uint8); o[L == 1] = (0, 0, 255); o[L == 2] = (o[L == 2] * 0.5 + 60).astype(np.uint8)
    for q in tp.astype(int): cv2.circle(o, tuple(q), 1, (0, 255, 0), -1)
    cv2.circle(o, tuple(tip.astype(int)), 4, (255, 255, 0), 2)
    c = tp.mean(0).astype(int); tl = o[max(0, c[1] - 160):c[1] + 160, max(0, c[0] - 200):c[0] + 200]
    tl = cv2.resize(tl, (400, 320)); cv2.putText(tl, fr, (5, 20), 0, 0.6, (255, 255, 255), 2); tiles.append(tl)
cv2.imwrite(out, np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:4])]))
