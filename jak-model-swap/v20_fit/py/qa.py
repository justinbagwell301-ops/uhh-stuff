import numpy as np, json, cv2, sys
sys.path.insert(0, '/home/user/work/py')
import cam
from model import Model, render_idx
SC = 0.5
def sheet(M, poses, frames, out, cols=6, size=300):
    tiles = []
    for fr in frames:
        p = poses.get(str(fr))
        v = cv2.resize(cv2.imread(f'/home/user/work/fr/f_{int(fr):03d}.png'), None, fx=SC, fy=SC, interpolation=cv2.INTER_AREA)
        H, W = v.shape[:2]
        if p is None or not np.all(np.isfinite(p['t'])):
            t = v[:size, :size].copy(); cv2.putText(t, f'{fr} none', (5, 25), 0, 0.7, (0, 0, 255), 2); tiles.append(t); continue
        R = np.array(p['R']); t_ = np.array(p['t']); f = p['f']
        lab, buf = render_idx(M, R, t_, f * SC, cam.W / 2 * SC, cam.H / 2 * SC, W, H)
        o = v.copy()
        for L, col in ((2, (0, 255, 0)), (4, (255, 255, 0)), (1, (0, 0, 255))):
            m = (lab == L).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            b = m - cv2.erode(m, np.ones((3, 3), np.uint8)); o[b > 0] = col
        uv, _ = cam.proj(np.array([[0, 2.45, 0.2]]), R, t_, f * SC, cam.W / 2 * SC, cam.H / 2 * SC)
        cx, cy = np.clip(uv[0].astype(int), [size // 2, size // 2], [W - size // 2, H - size // 2])
        tl = o[cy - size // 2:cy + size // 2, cx - size // 2:cx + size // 2].copy()
        cv2.putText(tl, f'{fr} c={p.get("cost", 0):.1f}', (5, 25), 0, 0.7, (0, 255, 255), 2); tiles.append(tl)
    while len(tiles) % cols: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]))
if __name__ == '__main__':
    M = Model('/home/user/work/v18.glb'); P = json.load(open(sys.argv[1]))
    sheet(M, P, [int(x) for x in sys.argv[3].split(',')], sys.argv[2])
