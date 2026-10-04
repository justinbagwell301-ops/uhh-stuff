import cv2, sys, numpy as np
def zg(fr, x0, y0, w, h, sc=2, out=None):
    im = cv2.imread(f'/home/user/work/fr/f_{int(fr):03d}.png')[y0:y0 + h, x0:x0 + w]
    im = cv2.resize(im, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
    for X in range((x0 // 10 + 1) * 10, x0 + w, 10):
        c = (0, 255, 255) if X % 50 == 0 else (110, 110, 110); cv2.line(im, ((X - x0) * sc, 0), ((X - x0) * sc, h * sc), c, 1)
        if X % 50 == 0: cv2.putText(im, str(X), ((X - x0) * sc + 2, 12), 0, 0.4, (0, 255, 255), 1)
    for Y in range((y0 // 10 + 1) * 10, y0 + h, 10):
        c = (0, 255, 255) if Y % 50 == 0 else (110, 110, 110); cv2.line(im, (0, (Y - y0) * sc), (w * sc, (Y - y0) * sc), c, 1)
        if Y % 50 == 0: cv2.putText(im, str(Y), (2, (Y - y0) * sc - 3), 0, 0.4, (0, 255, 255), 1)
    cv2.putText(im, f'#{fr}', (w * sc - 60, h * sc - 8), 0, 0.7, (0, 0, 255), 2)
    cv2.imwrite(out, im)
if __name__ == '__main__':
    a = [int(x) for x in sys.argv[2:7]]; zg(a[0], a[1], a[2], a[3], a[4], out=sys.argv[1])
