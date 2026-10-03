import numpy as np, json
W, H = 2172, 1744
def look(eye, target, up=(0, 1, 0)):
    eye = np.array(eye, float); z = np.array(target, float) - eye; z /= np.linalg.norm(z)
    x = np.cross(-np.array(up, float), z); x /= np.linalg.norm(x); y = np.cross(z, x)
    R = np.stack([x, y, z]); return R, -R @ eye
def proj(X, R, t, f, cx=W / 2, cy=H / 2):
    Xc = X @ R.T + t
    return np.stack([f * Xc[:, 0] / Xc[:, 2] + cx, f * Xc[:, 1] / Xc[:, 2] + cy], 1), Xc[:, 2]
def rodrigues(r):
    th = np.linalg.norm(r)
    if th < 1e-12: return np.eye(3)
    k = r / th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
def camjson(cams, path):
    json.dump({n: {'R': np.asarray(c['R']).tolist(), 't': np.asarray(c['t']).tolist(), 'f': float(c['f']), 'W': W, 'H': H} for n, c in cams.items()}, open(path, 'w'))
