"""Reshape Jak's lower face to the U-shaped, flowing face of the launcher video (replaces face_reshape.py from v16 on).

Measured from the video's most frontal frames, in units of the eye spacing D (iris to iris = 0.2418 in model units):
  the face is ~1.8 D wide from the eyes down to the mouth, ~1.3 D at the lower lip, ~0.9 D near the chin and ends ~1.4 D below the eyes in a
  round chin; the old model was only ~1.2 D wide at the mouth (a V) and its chin was shortened by face_reshape.
Two smooth warps, applied to the skin and to every part that sits on it (teeth, brows, eyelids, lash, earrings) so they stay together:
  1) the lower face is lengthened a little (nose, mouth and chin move down; nothing at or above the eyes moves),
  2) the width at each height is re-mapped toward the video's U: x -> F_y(x), identity near the centre line and across the eye area,
     out to the new edge at the jaw/cheek, so the sides run down straight and then curve round the chin.
Nothing that touches the eyelids moves: the warps are zero for |x|<0.19 above y=2.40.

    python3 face_u.py IN.glb OUT.glb [--width 1.0] [--length 1.0]
"""
import json,struct,sys,numpy as np
from gl import load
from writer import write
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def opt(k,d): return type(d)(sys.argv[sys.argv.index(k)+1]) if k in sys.argv else d
WIDTH,LENGTH=opt('--width',1.0),opt('--length',1.0)

# current face half-width by height: measured from the input model's own skin (measure_current); this table is only the fallback
CUR_Y=[2.10,2.14,2.17,2.19,2.21,2.23,2.25,2.27,2.29,2.31,2.33,2.35,2.37,2.39,2.41,2.43]
CUR_W=[0.04,0.058,0.073,0.098,0.110,0.120,0.121,0.118,0.118,0.126,0.144,0.165,0.177,0.182,0.186,0.186]
# lengthening: how far (down) things move, by original height. Eyes and above: 0.
LEN_Y=[2.40,2.38,2.317,2.28,2.245,2.20,2.15,2.10,2.05]
LEN_D=[0.000,0.016,0.044,0.065,0.097,0.105,0.085,0.045,0.000]
# target half-width by NEW height (after the lengthening). The cheek part follows the line the user drew on the renders: the face edge runs
# from beside the outer corner of the eye straight down and slightly inward (x=0.187 at y=2.44, x=0.17 at y=2.356), nothing pokes out
# anywhere below the eyes; below that the sides keep a gentle taper and then round off into the chin (a U, not a V).
TGT_Y=[2.09,2.10,2.12,2.14,2.16,2.18,2.20,2.23,2.27,2.31,2.356,2.38,2.41,2.44]
TGT_W=[0.000,0.015,0.040,0.068,0.095,0.118,0.133,0.146,0.153,0.158,0.164,0.173,0.186,0.186]
CENTRE=0.05      # |x| below this keeps its width (nose, centre of the lips)

def measure_current(P,I):
    """half-width of the head skin by height: max |x| per 0.02 band (front/side skin, ears excluded), smoothed, monotone-filled"""
    ys=np.arange(2.09,2.47,0.02); W=np.full(len(ys),np.nan)
    Q=P[np.unique(I)]
    for k,y0 in enumerate(ys):
        s_=Q[(Q[:,1]>=y0-0.01)&(Q[:,1]<y0+0.01)&(Q[:,2]>-0.05)&(np.abs(Q[:,0])<0.36)]
        if len(s_)>3: W[k]=np.abs(s_[:,0]).max()
    ok=~np.isnan(W); W=np.interp(ys,ys[ok],W[ok]); Ws=W.copy()
    for k in range(1,len(W)-1): Ws[k]=0.25*W[k-1]+0.5*W[k]+0.25*W[k+1]
    return ys,Ws
def lengthen(y): return np.interp(y,LEN_Y[::-1],LEN_D[::-1],left=0,right=0)*LENGTH
def field(P,collar=False,cur=None,rigid=False):
    cy,cw=cur if cur is not None else (CUR_Y,CUR_W)
    x,y,z=P[:,0],P[:,1],P[:,2]; ax=np.abs(x); sx=np.sign(x); D=np.zeros_like(P)
    front=ss(-0.22,-0.02,z) if not collar else ss(-0.30,-0.05,z)                                      # the back of the jaw/neck stays with the neck
    dy=-lengthen(y); D[:,1]=dy*np.where(y>2.0,1.0,0.0)*np.maximum(front,0.35*(ax<0.12))   # a little of it even at the back so the neck skin doesn't tear
    yn=y+dy                                                      # new height
    Wc=np.interp(y,cy,cw); Wt=np.interp(yn,TGT_Y,TGT_W,left=0.0,right=0.186); Wt=np.where(yn>2.44,Wc,Wt)
    delta=(Wt-Wc)*WIDTH
    # across the eye area (above y=2.40) nothing inside |x|<0.19 may move: the lids are fitted there
    eye_free=ss(2.375,2.40,y)*(1-ss(0.19,0.215,ax))      # fully still from y=2.40 up (the lids reach down to y=2.404)
    cen=np.interp(yn,[2.20,2.30],[0.03,CENTRE]); pw=np.interp(yn,[2.20,2.30],[1.0,1.35])   # slightly more even below the mouth; the exponent stays >=1 so the centre line can't pinch
    u=np.clip((ax-cen)/np.maximum(Wc-cen,1e-3),0,None)
    ramp=np.where(u<=1,u**pw,1.0)                                # 0 at the centre line .. 1 at the current edge
    wall=1-ss(Wc+0.015,Wc+0.07,ax) if not collar else 1-ss(Wc+0.13,Wc+0.22,ax)   # ears / hair beyond the face edge stay; the collar flaps go with the cheeks
    D[:,0]=sx*delta*ramp*wall*front*(1-eye_free)
    if rigid: D[:,0]=sx*delta          # earrings: keep their distance from the face edge, i.e. shift with the local edge change
    # small nose (as before): pull the tip back a touch and narrow it
    return D
if __name__=='__main__':
    SRC,OUT=[a for a in sys.argv[1:] if not a.startswith('--')][:2]
    g,pr,_=load(SRC); raw=open(SRC,'rb').read(); l=struct.unpack('<I',raw[12:16])[0]; sj=json.loads(raw[20:20+l]); blob=g.binary_blob()
    names=[m.name for m in g.materials]
    H=pr[names.index('Material__79')]; hd=(H['P'][H['I']][:,:,1]>1.9).all(1)
    CUR=measure_current(H['P'].astype(float),H['I'][hd]) if '--table' not in sys.argv else (CUR_Y,CUR_W)
    print('current half-width (measured):',' '.join('%.2f:%.3f'%(y,w) for y,w in zip(*CUR) if 2.15<=y<=2.43))
    PARTS={'Material__79','Material__78','Material__76','Material__77'}   # skin, teeth, brows(+tongue), earrings. The eyelids/lash are not moved at all.
    for d in pr:
        nm=names[d['mat']]
        if nm in ('Material__51','Material__50'):             # Shirt / Shirt2: the collar flaps beside the jaw follow it (otherwise the wider jaw pokes through them)
            P=d['P'].astype(float); Dv=field(P,collar=True,cur=CUR)*(P[:,1]>2.06)[:,None]; d['P']=(P+Dv).astype(np.float32); print(nm,'collar max move',np.abs(Dv).max(0).round(4)); continue
        if nm not in PARTS: continue
        P=d['P'].astype(float); Dv=field(P,cur=CUR,rigid=(nm=='Material__77'))
        if nm=='Material__79': Dv*=((P[:,1]>2.05)&(P[:,1]<2.65))[:,None]
        d['P']=(P+Dv).astype(np.float32)
        print(nm,'max move',np.abs(Dv).max(0).round(4))
    for d in pr:
        if 'N' not in d: d['N']=np.tile([0,0,1.0],(len(d['P']),1))
    print('wrote',OUT,write(sj,blob,pr,OUT,'jak-model-swap (U face)'))
