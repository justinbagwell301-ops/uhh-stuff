"""Rewrite a glb with some primitives' attribute/index arrays replaced (counts may change)."""
import json, struct, numpy as np, glb
DT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
def rebuild(src, dst, updates):
    J, BIN = glb.read(src); prims = J['meshes'][0]['primitives']
    repl = {}                                       # accessor index -> new array
    for pi, arrs in updates.items():
        pr = prims[pi]
        for k, arr in arrs.items():
            ai = pr['indices'] if k == 'indices' else pr['attributes'][k]; repl[ai] = np.asarray(arr)
    bv_of = {J['accessors'][ai]['bufferView']: ai for ai in repl}
    out = bytearray(); newviews = []
    for bi, bv in enumerate(J['bufferViews']):
        while len(out) % 4: out += b'\0'
        if bi in bv_of:
            ai = bv_of[bi]; a = J['accessors'][ai]; arr = repl[ai]
            data = np.ascontiguousarray(arr, dtype=DT[a['componentType']]).tobytes()
            a['count'] = int(arr.shape[0]); a['byteOffset'] = 0
            if 'min' in a or a['type'] == 'VEC3' and 'POSITION' in str(a.get('name', 'POSITION')):
                if arr.ndim == 2: a['min'] = arr.min(0).astype(float).tolist(); a['max'] = arr.max(0).astype(float).tolist()
                else: a['min'] = [float(arr.min())]; a['max'] = [float(arr.max())]
        else:
            off = bv.get('byteOffset', 0); data = bytes(BIN[off:off + bv['byteLength']])
        nb = dict(bv); nb['byteOffset'] = len(out); nb['byteLength'] = len(data); newviews.append(nb); out += data
    while len(out) % 4: out += b'\0'
    J['bufferViews'] = newviews; J['buffers'][0]['byteLength'] = len(out)
    js = json.dumps(J, separators=(',', ':')).encode(); js += b' ' * ((4 - len(js) % 4) % 4)
    with open(dst, 'wb') as fh:
        fh.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(out)))
        fh.write(struct.pack('<II', len(js), 0x4E4F534A)); fh.write(js); fh.write(struct.pack('<II', len(out), 0x004E4942)); fh.write(bytes(out))
