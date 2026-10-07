import numpy as np, cv2, sys
def combine(d, sigma=22.0, iters=3):
    C=d['cols'].astype(np.float32); W=d['ws'].astype(np.float32)
    sw=W.sum(0); m=(W[:,:,None]*C).sum(0)/np.maximum(sw,1e-6)[:,None]
    for _ in range(iters):
        r=np.linalg.norm(C-m[None],axis=2)
        Wr=W*np.exp(-(r/sigma)**2)
        sw=Wr.sum(0); m=(Wr[:,:,None]*C).sum(0)/np.maximum(sw,1e-6)[:,None]
    return m, sw, W.sum(0)
if __name__=='__main__':
    d=np.load(sys.argv[1]); N=int(sys.argv[2]); out=sys.argv[3]
    m,sw,w0=combine(d)
    ys,xs=d['ys'],d['xs']
    img=np.zeros((N,N,3),np.uint8); img[ys,xs]=np.clip(m,0,255).astype(np.uint8)
    cov=np.zeros((N,N),np.float32); cov[ys,xs]=sw
    fb=np.zeros((N,N,3),np.uint8); fb[ys,xs]=d['fallback']
    cv2.imwrite(out+'_video.png',img); cv2.imwrite(out+'_fb.png',fb)
    cv2.imwrite(out+'_cov.png',np.clip(cov/np.percentile(sw[sw>0],90)*255,0,255).astype(np.uint8))
    np.save(out+'_m.npy',m); np.save(out+'_sw.npy',sw)
    print('covered frac',(sw>0.3).mean())
