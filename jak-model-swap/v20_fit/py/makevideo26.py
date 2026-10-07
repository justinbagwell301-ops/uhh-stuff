import numpy as np, json, sys, subprocess, cv2, os
sys.path.insert(0, '/home/user/work/py')
import cam
from scipy.spatial.transform import Rotation as Rot, Slerp
S = json.load(open('/home/user/work/fit26/track26.json'))
N30 = len(os.listdir('/home/user/work/fr30'))
poses = {}
for j in range(1, N30 + 1):
    k = (j - 1) / 3 + 1; k0 = int(np.floor(k)); k1 = int(np.ceil(k))
    if k0 == k1:
        if str(k0) in S: poses[j] = (np.array(S[str(k0)]['R']), np.array(S[str(k0)]['t']))
        continue
    a = [x for x in range(k0, k0 - 2, -1) if str(x) in S]; b = [x for x in range(k1, k1 + 2) if str(x) in S]
    if not a or not b or b[0] - a[0] > 2: continue
    a, b = a[0], b[0]; s = (k - a) / (b - a)
    Ra, Rb = np.array(S[str(a)]['R']), np.array(S[str(b)]['R'])
    R = Slerp([0, 1], Rot.from_matrix([Ra, Rb]))([s]).as_matrix()[0]
    poses[j] = (R, (1 - s) * np.array(S[str(a)]['t']) + s * np.array(S[str(b)]['t']))
print(len(poses), 'video frames with a pose')
cams = {f'{j:04d}': {'R': R.tolist(), 't': t.tolist(), 'f': 6000., 'W': cam.W, 'H': cam.H} for j, (R, t) in poses.items()}
json.dump(cams, open('/home/user/work/fit26/vid_cams26.json', 'w'))
if len(sys.argv) > 1 and sys.argv[1] == 'render':
    procs = [subprocess.Popen(['python3', '/home/user/work/py/brender.py', g, '/home/user/work/fit26/vid_cams26.json', d, '0.5', 'flat'],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for g, d in (('/home/user/work/v25s_down45.glb', '/home/user/work/vid26/v25s'), ('/home/user/work/v26_down45.glb', '/home/user/work/vid26/v26'), ('/home/user/work/v26s_down45.glb', '/home/user/work/vid26/v26s'))]
    for p in procs: p.wait()
if len(sys.argv) > 1 and sys.argv[1] in ('render', 'compose'):
    os.makedirs('/home/user/work/vid26/out', exist_ok=True)
    js = sorted(poses); cen = []
    for j in js:
        R, t = poses[j]; uv, _ = cam.proj(np.array([[0, 2.42, 0.12]]), R, t, 3000., cam.W / 4, cam.H / 4); cen.append(uv[0])
    cen = np.array(cen)
    # smooth crop centre within continuous runs
    sm = cen.copy()
    for i in range(len(js)):
        nb = [q for q in range(i - 6, i + 7) if 0 <= q < len(js) and abs(js[q] - js[i]) == abs(q - i)]
        sm[i] = cen[nb].mean(0)
    C = 150; OUT = 360; n = 0; prev = None
    for i, j in enumerate(js):
        v = cv2.resize(cv2.imread(f'/home/user/work/fr30/f_{j:04d}.png'), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        tiles = [v]
        for m in ('v25s', 'v26', 'v26s'):
            r = cv2.imread(f'/home/user/work/vid26/{m}/{j:04d}.png', cv2.IMREAD_UNCHANGED); a = r[..., 3:] / 255.
            tiles.append((r[..., :3] * a + v * (1 - a)).astype(np.uint8))
        cx, cy = np.clip(sm[i].astype(int), C, [v.shape[1] - C, v.shape[0] - C])
        crops = [cv2.resize(x[cy - C:cy + C, cx - C:cx + C], (OUT, OUT), interpolation=cv2.INTER_CUBIC) for x in tiles]
        frame = np.hstack(crops); hdr = np.full((40, frame.shape[1], 3), 20, np.uint8)
        for q, l in enumerate(['PS3 launcher video', 'v25 (before)', 'v26 animated eyes', 'v26 static eyes']): cv2.putText(hdr, l, (10 + q * OUT, 28), 0, 0.7, (255, 255, 255), 2)
        cv2.putText(hdr, f'{(j - 1) / 30:5.2f}s', (frame.shape[1] - 95, 28), 0, 0.6, (180, 180, 180), 1)
        frame = np.vstack([hdr, frame])
        if prev is not None and j - prev > 1:              # cut between tracked stretches: short black gap
            for _ in range(8): cv2.imwrite(f'/home/user/work/vid26/out/{n:05d}.png', np.zeros_like(frame)); n += 1
        cv2.imwrite(f'/home/user/work/vid26/out/{n:05d}.png', frame); n += 1; prev = j
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', '30', '-i', '/home/user/work/vid26/out/%05d.png', '-c:v', 'libx264', '-crf', '20',
                    '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '/home/user/work/vid26/jak_v26_side_by_side.mp4'])
    print('frames written', n)
