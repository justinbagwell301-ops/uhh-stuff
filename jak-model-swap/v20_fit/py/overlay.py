# overlay.py poses.json glb outprefix [frames...]: render model at poses, composite with video frames
import sys, json, subprocess, cv2, numpy as np, os
poses, glbp, outp = sys.argv[1:4]
P = json.load(open(poses)); frames = sys.argv[4:] or list(P)
sub = {k: P[k] for k in frames}
tmp = outp + '_cams.json'; json.dump(sub, open(tmp, 'w'))
rd = outp + '_r'; subprocess.run(['python3', '/home/user/work/py/brender.py', glbp, tmp, rd, '0.5'], capture_output=True)
rows = []
for fr in frames:
    v = cv2.imread(f'/home/user/work/fr/f_{int(fr):03d}.png'); v = cv2.resize(v, None, fx=0.5, fy=0.5)
    r = cv2.imread(f'{rd}/{fr}.png', cv2.IMREAD_UNCHANGED)
    a = r[..., 3:] / 255.; comp = (r[..., :3] * a + v * (1 - a)).astype(np.uint8)
    blend = (0.5 * comp + 0.5 * v).astype(np.uint8)
    ys, xs = np.where(r[..., 3] > 0)
    # crop around head: use projected model bbox top part
    cx, cy = int(np.median(xs)), int(np.percentile(ys, 20))
    x0 = max(0, cx - 220); y0 = max(0, cy - 220)
    crop = lambda im: im[y0:y0 + 440, x0:x0 + 440]
    e = cv2.Canny(cv2.cvtColor(v, cv2.COLOR_BGR2GRAY), 40, 100); edge = v.copy() // 2
    m = cv2.Canny((r[..., 3] > 128).astype(np.uint8) * 255, 50, 100)
    edge[e > 0] = (255, 255, 255); edge[cv2.dilate(m, None) > 0] = (0, 0, 255)
    row = np.hstack([crop(v), crop(comp), crop(blend), crop(edge)])
    cv2.putText(row, fr, (8, 28), 0, 0.9, (0, 255, 255), 2)
    rows.append(row)
H = max(r.shape[0] for r in rows)
rows = [np.pad(r, ((0, H - r.shape[0]), (0, 1760 - r.shape[1]), (0, 0))) for r in rows]
cv2.imwrite(outp + '.jpg', np.vstack(rows))
