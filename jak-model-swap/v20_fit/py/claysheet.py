import json, subprocess, cv2, numpy as np, sys
sys.path.insert(0, '/home/user/work/py'); import cam
out = sys.argv[1]; fr = sys.argv[2].split(','); glbs = sys.argv[3:]
KP = json.load(open('/home/user/work/trk/keyposes.json')); json.dump({k: KP[k] for k in fr}, open('/tmp/cs.json', 'w'))
dirs = []
for i, g in enumerate(glbs):
    d = f'/tmp/cs_{i}'; subprocess.run(['python3', '/home/user/work/py/brender.py', g, '/tmp/cs.json', d, '1.0', 'clay'], capture_output=True); dirs.append(d)
rows = []
for f in fr:
    po = KP[f]; uv, _ = cam.proj(np.array([[0, 2.33, 0.15]]), np.array(po['R']), np.array(po['t']), po['f']); cx, cy = uv[0].astype(int)
    v = cv2.imread(f'/home/user/work/fr/f_{int(f):03d}.png'); t = [v]
    for d in dirs:
        r = cv2.imread(f'{d}/{f}.png', cv2.IMREAD_UNCHANGED); a = r[..., 3:] / 255.; t.append((r[..., :3] * a + np.full_like(v, 60) * (1 - a)).astype(np.uint8))
    S = 320; rows.append(np.hstack([x[cy - S // 2:cy + S // 2, cx - S // 2:cx + S // 2] for x in t]))
cv2.imwrite(out, np.vstack(rows))
