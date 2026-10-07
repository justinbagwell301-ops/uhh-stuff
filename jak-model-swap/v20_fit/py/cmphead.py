# cmpsheet.py out.jpg frames glbA glbB ... : video | model renders... | blend(video, last)
import sys, json, subprocess, cv2, numpy as np
sys.path.insert(0, '/home/user/work/py'); import cam
out = sys.argv[1]; frames = sys.argv[2].split(','); glbs = sys.argv[3:]
KP = json.load(open('/home/user/work/trk/track_final.json'))
json.dump({k: KP[k] for k in frames}, open('/tmp/cmp_cams.json', 'w'))
dirs = []
for i, g in enumerate(glbs):
    d = f'/tmp/cmp_r{i}'; subprocess.run(['python3', '/home/user/work/py/brender.py', g, '/tmp/cmp_cams.json', d, '1.0'], capture_output=True); dirs.append(d)
rows = []
for fr in frames:
    po = KP[fr]; uv, _ = cam.proj(np.array([[0, 2.75, -0.05]]), np.array(po['R']), np.array(po['t']), po['f']); cx, cy = uv[0].astype(int)
    v = cv2.imread(f'/home/user/work/fr/f_{int(fr):03d}.png'); tiles = [v]
    for d in dirs:
        r = cv2.imread(f'{d}/{fr}.png', cv2.IMREAD_UNCHANGED); a = r[..., 3:] / 255.; tiles.append((r[..., :3] * a + v * (1 - a)).astype(np.uint8))
    S = 760; c = [cv2.resize(t[max(0,cy - S // 2):cy + S // 2, max(0,cx - S // 2):cx + S // 2], (300, 300)) for t in tiles]
    c.append((0.5 * c[0] + 0.5 * c[-1]).astype(np.uint8))
    rows.append(np.hstack(c))
cv2.imwrite(out, cv2.resize(np.vstack(rows), None, fx=0.7, fy=0.7))
