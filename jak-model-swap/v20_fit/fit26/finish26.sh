#!/bin/bash
set -e; cd /home/user/work
python3 py/finish25.py v26 v26.glb v26_preview.glb 2>&1 | grep "mouth paint"
python3 py/finish25.py v26s v26s.glb 2>&1 | grep "mouth paint"
for f in v26 v26_preview v26s; do python3 fit26/apply_mouth.py $f.glb $f.glb >/dev/null; done
python3 - <<'PY'
import sys; sys.path.insert(0,'/home/user/work/py'); sys.path.insert(0,'/home/user/uhh-stuff/jak-model-swap/tools')
import numpy as np, glb, skel
from glbwrite import write
for ang in [0,8,15,22]:
    G=skel.globals_({'mouth':skel.R((1,0,0),ang)}); src='/home/user/work/v26s.glb'; J,B,P=glb.prims(src)
    write(src,'/tmp/mm_%d.glb'%ang,{i:skel.apply(d['POSITION'].astype(float),d['JOINTS_0'],d['WEIGHTS_0'],G) for i,d in enumerate(P)})
PY
for a in 0 8 15 22; do python3 py/brender.py /tmp/mm_$a.glb /tmp/mcams.json /tmp/rmt_$a 1 flat >/dev/null 2>&1; python3 py/brender.py /tmp/mm_$a.glb /tmp/mcams.json /tmp/rmtl_$a 1 tex >/dev/null 2>&1; done
python3 - <<'PY'
import cv2,numpy as np,sys
rows=[]
for d in ['rmt','rmtl']:
    for v in ['q34','front']:
        t=[]
        for a in [0,8,15,22]:
            im=cv2.imread('/tmp/%s_%d/%s.png'%(d,a,v),cv2.IMREAD_UNCHANGED); al=im[:,:,3:]/255.; t.append(cv2.resize((im[:,:,:3]*al+60*(1-al)).astype(np.uint8)[60:540,60:540],(260,260)))
        rows.append(np.concatenate(t,1))
cv2.imwrite('/tmp/claude-0/-home-user-uhh-stuff/9a1f4ee4-5858-5447-885b-689b5c595735/scratchpad/mouth26g.jpg',np.concatenate(rows,0))
PY
