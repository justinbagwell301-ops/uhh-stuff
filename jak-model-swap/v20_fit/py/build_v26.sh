#!/bin/bash
# v25 pipeline: eyes (PS3 opening + raised socket) -> head atlas -> AO -> PS3 bake -> shading field -> texture -> glb
set -e
cd /home/user/work
BAND=${1:-0.03}; TAG=${2:-v25}; BASE=${3:-v23.glb}
if [[ "$TAG" == *s ]]; then EYE_LO=0.02 EYE_HI=0.07 python3 py/eyes_static.py $BASE ${TAG}e.glb $BAND | grep socket; else EYE_LO=0.02 EYE_HI=0.07 python3 py/animeyes25.py $BASE ${TAG}e.glb 0.012 ${TAG}e_preview.glb $BAND | grep socket; fi
python3 py/headsplit.py ${TAG}e.glb bake/split_${TAG}.npz
python3 py/bl_unwrap.py 66 bake/split_${TAG}.npz bake/uv_${TAG}.npy | tail -1
python3 py/ao.py ${TAG}e.glb bake/split_${TAG}.npz bake/ao_${TAG}.npz 2>/dev/null | tail -1
TRK=fit26/track26.json python3 py/bake_run.py ${TAG}e.glb 1024 bake/s_${TAG}.npz bake/split_${TAG}.npz bake/uv_${TAG}.npy | tail -1
python3 py/bake_combine.py bake/s_${TAG}.npz 1024 bake/b_${TAG}
python3 - <<PY
import sys; sys.path.insert(0,'/home/user/work/py')
import numpy as np, shadefield
rel,known=shadefield.field('bake/s_${TAG}.npz','bake/b_${TAG}_m.npy','bake/b_${TAG}_sw.npy','bake/split_${TAG}.npz','bake/ao_${TAG}.npz')
np.save('bake/shade_${TAG}.npy',rel)
PY
