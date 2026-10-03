"""Reshape Jak's lower face into the egg / U shape the user drew (replaces face_u.py, which made the chin too long and V-shaped).

What the user's lines say (front and profile, drawn on renders and on frames of the launcher video):
  front : the face edge runs straight down from beside the outer corner of the eye, a hair inward (x=0.187 at y=2.448, 0.170 at y=2.356),
          keeps going nearly vertical to about the mouth, then curves round in a short, wide, round U chin (a half ellipse, not a V).
  side  : the jaw rounds off under the cheek and the underside of the chin is nearly flat just under the mouth (y~2.22-2.23).
The original chin underside already sits at y~2.215, so the chin is NOT lengthened (v19/v20 lengthened it to y~2.10, which made the V).
Only the cheek/jaw is widened (the original jaw column at the mouth is only ~0.12 wide against ~0.185 at the cheeks, which is the 'boney' step),
the mouth/nose are lowered a little (as in the video), and the neck and the jaw underside are left alone.
Parts that sit on the skin (teeth, brows, earrings, collar flaps) follow. Eyelids and everything at/above y=2.40 never move.

    python3 face_egg.py IN.glb OUT.glb [--width 1.0] [--drop 1.0] [--lift 0.0]
--lift raises the outer jaw underside (only the sides; the chin centre stays where it is), so the bottom of the face is a U / oval seen from the front
and the jaw edge rises toward the ear as in the user's side drawing. Use it on the first pass only.
Run it twice: once with the default drop, then (after smoothing) again with --drop 0 to correct the outline. The current width is the
rendered front silhouette of the skin, which is what the eye sees (vertex positions alone come out ~0.01 narrow after smoothing).
"""
import json,struct,sys,numpy as np
from gl import load
from writer import write
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def opt(k,d): return type(d)(sys.argv[sys.argv.index(k)+1]) if k in sys.argv else d
WIDTH,DROP,LIFT=opt('--width',1.0),opt('--drop',1.0),opt('--lift',0.0)

CHIN_Y=2.215                 # underside of the chin: stays where the model has it
FADE_Y0,FADE_Y1=2.13,2.275   # the widening fades in over this height range
NO_NARROW_Y=2.235            # below this height the jaw is never narrowed (above it the outline can be corrected either way)
# mouth/nose drop (down), by original height; the chin bottom and everything below does not move
DROP_Y=[2.40,2.38,2.317,2.28,2.25,2.22,2.215]
DROP_D=[0.000,0.011,0.032,0.026,0.014,0.003,0.000]
# egg: half-width by NEW height. Cheek line from the user's drawing, vertical-ish sides, then a half-ellipse (centre 2.31, a=0.165, b=0.09) into the chin
SIDE_Y=[2.44,2.41,2.38,2.356,2.335]
SIDE_W=[0.186,0.187,0.178,0.170,0.167]
EL_Y0,EL_A,EL_B=2.335,0.167,0.118
def target_width(yn):
    ell=EL_A*np.sqrt(np.clip(1-((EL_Y0-yn)/EL_B)**2,0,1))
    side=np.interp(yn,SIDE_Y[::-1],SIDE_W[::-1],left=SIDE_W[-1],right=SIDE_W[0])
    return np.where(yn>=EL_Y0,side,ell)

def measure_current(P,I):
    """half-width of the head skin by height: max |x| per 0.02 band (front/side skin, ears excluded), smoothed"""
    ys=np.arange(2.15,2.47,0.02); W=np.full(len(ys),np.nan); Q=P[np.unique(I)]
    for k,y0 in enumerate(ys):
        s_=Q[(Q[:,1]>=y0-0.01)&(Q[:,1]<y0+0.01)&(Q[:,2]>-0.05)&(np.abs(Q[:,0])<0.36)]
        if len(s_)>3: W[k]=np.abs(s_[:,0]).max()
    ok=~np.isnan(W); W=np.interp(ys,ys[ok],W[ok]); Ws=W.copy()
    for k in range(1,len(W)-1): Ws[k]=0.25*W[k-1]+0.5*W[k]+0.25*W[k+1]
    return ys,Ws
def silhouette_current(path):
    from sil_front import silhouette
    ys=np.arange(2.15,2.461,0.01); W=silhouette(path,ys); Ws=W.copy()
    for k in range(1,len(W)-1): Ws[k]=0.25*W[k-1]+0.5*W[k]+0.25*W[k+1]
    return ys,Ws
def field(P,cur,collar=False,rigid=False):
    cy,cw=cur; x,y,z=P[:,0],P[:,1],P[:,2]; ax=np.abs(x); sx=np.sign(x); D=np.zeros_like(P)
    front=ss(-0.22,-0.02,z) if not collar else ss(-0.30,-0.05,z)             # the back of the jaw/neck stays with the neck
    drop=np.interp(y,DROP_Y[::-1],DROP_D[::-1],left=0,right=0)*DROP
    D[:,1]=-drop*np.maximum(front,0.35*(ax<0.12))
    yn=y-drop*np.maximum(front,0.35*(ax<0.12))
    Wc=np.interp(y,cy,cw); Wt=target_width(yn); Wt=np.where(yn>2.44,Wc,Wt)
    g=ss(FADE_Y0,FADE_Y1,yn)                                                   # long, soft fade into the jaw underside: a short one leaves a groove along the jaw line
    delta=(Wt-Wc)*WIDTH
    delta=np.where(yn<NO_NARROW_Y,np.maximum(delta,0),delta)*g                 # the lower jaw is only ever widened, never narrowed (its bottom outline is the model's own)
    eye_free=ss(2.375,2.40,y)*(1-ss(0.19,0.215,ax))                            # fully still from y=2.40 up (the lids reach down to y=2.404)
    cen=0.03+0.02*ss(2.22,2.30,yn)                                             # |x| below this keeps its width (centre of the chin and lips)
    u=np.clip((ax-cen)/np.maximum(Wc-cen,1e-3),0,None); ramp=np.where(u<=1,u**1.2,1.0)   # exponent >=1 so the centre line can't pinch
    wall=1-ss(Wc+0.015,Wc+0.07,ax) if not collar else 1-ss(Wc+0.13,Wc+0.22,ax)   # ears/hair beyond the face edge stay; the collar flaps go with the cheeks
    D[:,0]=sx*delta*ramp*wall*front*(1-eye_free)
    if LIFT>0 and not collar:                                                  # jaw lift: sides of the jaw underside move up, the chin centre does not
        side=ss(0.03,0.16,ax)**1.5; band=ss(2.12,2.20,y)*(1-ss(2.27,2.33,y)); zf=ss(0.0,0.12,z)
        D[:,1]+=LIFT*side*band*zf
    if rigid: D[:,0]=sx*delta                                                  # earrings: shift with the local face edge so they keep hanging beside the jaw
    return D
if __name__=='__main__':
    SRC,OUT=[a for a in sys.argv[1:] if not a.startswith('--')][:2]
    g,pr,_=load(SRC); raw=open(SRC,'rb').read(); l=struct.unpack('<I',raw[12:16])[0]; sj=json.loads(raw[20:20+l]); blob=g.binary_blob()
    names=[m.name for m in g.materials]
    H=pr[names.index('Material__79')]; hd=(H['P'][H['I']][:,:,1]>1.9).all(1)
    CUR=silhouette_current(SRC) if '--vertex-width' not in sys.argv else measure_current(H['P'].astype(float),H['I'][hd])
    print('current half-width (silhouette):',' '.join('%.2f:%.3f'%(y,w) for y,w in zip(*CUR) if 2.19<=y<=2.43))
    PARTS={'Material__79','Material__78','Material__76','Material__77'}   # skin, teeth, brows(+tongue), earrings. The eyelids/lash are not moved at all.
    for d in pr:
        nm=names[d['mat']]
        if nm in ('Material__51','Material__50'):                         # Shirt / Shirt2: the collar flaps beside the jaw follow it
            P=d['P'].astype(float); Dv=field(P,CUR,collar=True)*(P[:,1]>2.06)[:,None]; d['P']=(P+Dv).astype(np.float32); print(nm,'collar max move',np.abs(Dv).max(0).round(4)); continue
        if nm not in PARTS: continue
        P=d['P'].astype(float); Dv=field(P,CUR,rigid=(nm=='Material__77'))
        if nm=='Material__79': Dv*=((P[:,1]>2.05)&(P[:,1]<2.65))[:,None]
        d['P']=(P+Dv).astype(np.float32); print(nm,'max move',np.abs(Dv).max(0).round(4))
    for d in pr:
        if 'N' not in d: d['N']=np.tile([0,0,1.0],(len(d['P']),1))
    print('wrote',OUT,write(sj,blob,pr,OUT,'jak-model-swap (egg face)'))
