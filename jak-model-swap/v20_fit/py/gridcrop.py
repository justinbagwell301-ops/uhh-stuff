import cv2, numpy as np, sys
def gridcrop(img, x0, y0, size=500, step=25, out=None, scale=1.6):
    c = img[y0:y0 + size, x0:x0 + size].copy()
    c = cv2.resize(c, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    for k in range(0, size + 1, step):
        col = (0, 255, 255) if k % 100 == 0 else (160, 160, 160)
        th = 1
        p = int(k * scale)
        cv2.line(c, (p, 0), (p, c.shape[0]), col, th); cv2.line(c, (0, p), (c.shape[1], p), col, th)
        if k % 100 == 0:
            cv2.putText(c, str(x0 + k), (p + 2, 14), 0, 0.45, (0, 255, 255), 1)
            cv2.putText(c, str(y0 + k), (2, p - 3), 0, 0.45, (0, 255, 255), 1)
    if out: cv2.imwrite(out, c)
    return c
if __name__ == '__main__':
    n, x0, y0 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    size = int(sys.argv[4]) if len(sys.argv) > 4 else 500
    gridcrop(cv2.imread(f'/home/user/work/fr/f_{n:03d}.png'), x0, y0, size, out=f'/home/user/work/gc/g_{n:03d}.jpg')
