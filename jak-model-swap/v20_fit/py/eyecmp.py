import json, subprocess, cv2, numpy as np, sys
sys.path.insert(0, '/home/user/work/py'); import cam
out = sys.argv[1]; fr = sys.argv[2].split(','); glbs = sys.argv[3:]
T = json.load(open('/home/user/work/trk/track_final.json')); json.dump({k: T[k] for k in fr}, open('/tmp/ec.json', 'w'))
dirs = []
for i, g in enumerate(glbs):
    d = f'/tmp/ec_{i}'; subprocess.run(['python3', '/home/user/work/py/brender.py', g, '/tmp/ec.json', d, '1.0', 'tex'], capture_output=True); dirs.append(d)
rows = []
for f in fr:
    po = T[f]; uv, _ = cam.proj(np.array([[0, 2.48, 0.3]]), np.array(po['R']), np.array(po['t']), po['f']); cx, cy = uv[0].astype(int)
    v = cv2.imread(f'/home/user/work/fr/f_{int(f):03d}.png'); t = [v]
    for d in dirs:
        r = cv2.imread(f'{d}/{f}.png', cv2.IMREAD_UNCHANGED); a = r[..., 3:] / 255.; t.append((r[..., :3] * a + v * (1 - a)).astype(np.uint8))
    rows.append(np.hstack([cv2.resize(x[cy - 110:cy + 110, cx - 190:cx + 190], (380, 220)) for x in t]))
cv2.imwrite(out, np.vstack(rows))
