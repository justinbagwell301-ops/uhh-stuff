import numpy as np, json
E=json.load(open('rip_eyes.json'))
def eye_tex(ir=0.30,col=(30,60,150)):
    n=128; T=np.full((n,n,3),245.,np.float32); yy,xx=(np.mgrid[0:n,0:n]+0.5)/n
    r=np.hypot(xx-0.5,(yy-0.5)*1.0); T[r<ir]=col; T[r<ir*0.45]=(10,10,20)
    T[(np.abs(xx-0.5)<0.5)&((yy<0.02)|(yy>0.98)|(xx<0.02)|(xx>0.98))]=(245,245,245)
    return T
def add(pr,tx,which='jak'):
    tx.append(eye_tex()); ti=len(tx)-1
    keys=[k for k in E if k.startswith('rip_'+('jak' if which=='jak' else 'dax'))]
    for k in keys:
        e=E[k]; P=np.array(e['P']); n=len(P)
        pr.append(dict(P=P,Q=P,UV=np.array(e['UV']),I=np.array(e['I']),mat=ti,J=np.c_[np.array(e['J'])],W=np.array(e['W'])))
