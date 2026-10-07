import numpy as np, cv2, sys, glb
sys.path.insert(0, '/home/user/work/py')
from headmesh import Head
def plot(Vs, cols, out, labels):
    W, H = 1300, 640; im = np.full((H, W, 3), 255, np.uint8); s = 1500
    # panel 1: side profile of the face front (midline), z -> right, y -> up
    def p1(z, y): return (int(20 + (z - 0.05) * s), int(H - 20 - (y - 2.08) * s))
    for y in np.arange(2.1, 2.48, 0.02):
        cv2.line(im, p1(0.05, y), p1(0.42, y), (235, 235, 235), 1)
        if abs((y * 100) % 10) < 1e-6 or abs(y * 100 % 10 - 10) < 1e-6: cv2.putText(im, f'{y:.2f}', p1(0.05, y), 0, 0.4, (120, 120, 120), 1)
    for V, c in zip(Vs, cols):
        M = V[(np.abs(V[:, 0]) < 0.005) & (V[:, 1] > 2.08) & (V[:, 1] < 2.48) & (V[:, 2] > 0.1)]
        # keep the outermost (max z) point per y bin = silhouette
        b = np.round(M[:, 1] / 0.003).astype(int); best = {}
        for k, (y, z) in zip(b, M[:, [1, 2]]):
            if k not in best or z > best[k][1]: best[k] = (y, z)
        for y, z in best.values(): cv2.circle(im, p1(z, y), 2, c, -1)
    cv2.putText(im, 'side profile (centre line)', (20, 20), 0, 0.5, (0, 0, 0), 1)
    # panel 2: front outline = max |x| per height of the lower face (front half)
    def p2(x, y): return (int(760 + x * s), int(H - 20 - (y - 2.08) * s))
    for y in np.arange(2.1, 2.48, 0.02): cv2.line(im, p2(-0.3, y), p2(0.3, y), (235, 235, 235), 1)
    for V, c in zip(Vs, cols):
        M = V[(V[:, 2] > 0.02) & (V[:, 1] > 2.08) & (V[:, 1] < 2.48)]
        b = np.round(M[:, 1] / 0.004).astype(int)
        for k in np.unique(b):
            Mk = M[b == k]; xr = Mk[:, 0].max(); xl = Mk[:, 0].min(); y = Mk[:, 1].mean()
            cv2.circle(im, p2(xr, y), 2, c, -1); cv2.circle(im, p2(xl, y), 2, c, -1)
    cv2.putText(im, 'front width (front half of head)', (500, 20), 0, 0.5, (0, 0, 0), 1)
    for i, (l, c) in enumerate(zip(labels, cols)): cv2.putText(im, l, (1100, 40 + 20 * i), 0, 0.5, c, 2)
    cv2.imwrite(out, im)
if __name__ == '__main__':
    J, BIN, P = glb.prims('/home/user/work/v18.glb'); head = Head(P)
    Vs = [head.V] + [np.load(p) for p in sys.argv[2:]]
    plot(Vs, [(0, 0, 0), (0, 0, 255), (0, 160, 0), (255, 0, 0)][:len(Vs)], sys.argv[1], ['v18'] + [p.split('/')[-1] for p in sys.argv[2:]])
