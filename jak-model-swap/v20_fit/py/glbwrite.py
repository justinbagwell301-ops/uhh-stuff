import json, struct, numpy as np, glb
from scipy.spatial import cKDTree
def write(src, dst, newpos, newnorm=None):
    """newpos/newnorm: {prim_index: array (n,3)} replacing POSITION / NORMAL data in place."""
    J, BIN = glb.read(src); BIN = bytearray(BIN); newnorm = newnorm or {}
    prims = J['meshes'][0]['primitives']
    for pi, arr in list(newpos.items()) + [(k, v) for k, v in newnorm.items()]:
        pass
    def put(ai, arr):
        a = J['accessors'][ai]; bv = J['bufferViews'][a['bufferView']]
        assert a['componentType'] == 5126 and a['type'] == 'VEC3' and bv.get('byteStride', 12) in (0, 12)
        off = bv.get('byteOffset', 0) + a.get('byteOffset', 0); data = np.asarray(arr, np.float32).tobytes()
        assert len(data) == a['count'] * 12
        BIN[off:off + len(data)] = data
        return a
    for pi, arr in newpos.items():
        a = put(prims[pi]['attributes']['POSITION'], arr)
        a['min'] = np.asarray(arr).min(0).astype(float).tolist(); a['max'] = np.asarray(arr).max(0).astype(float).tolist()
    for pi, arr in newnorm.items():
        put(prims[pi]['attributes']['NORMAL'], arr)
    js = json.dumps(J, separators=(',', ':')).encode(); js += b' ' * ((4 - len(js) % 4) % 4)
    BIN = bytes(BIN); BIN += b'\0' * ((4 - len(BIN) % 4) % 4)
    total = 12 + 8 + len(js) + 8 + len(BIN)
    with open(dst, 'wb') as fh:
        fh.write(struct.pack('<III', 0x46546C67, 2, total)); fh.write(struct.pack('<II', len(js), 0x4E4F534A)); fh.write(js)
        fh.write(struct.pack('<II', len(BIN), 0x004E4942)); fh.write(BIN)
def build(src, dst, P, head, Vnew, w):
    """apply the welded head displacement to the head prim and carry it to nearby parts."""
    D = Vnew - head.V
    newpos, newnorm = {}, {}
    d = P[head.pi]; X = d['POSITION'].astype(np.float64)
    newpos[head.pi] = X + D[head.inv]
    # normals: blend original normals with recomputed welded normals where the face changed
    vn_old = head.vert_normals(head.V); vn_new = head.vert_normals(Vnew)
    N0 = d['NORMAL'].astype(np.float64)
    rot = vn_new[head.inv] - vn_old[head.inv]
    moved = np.linalg.norm(D, axis=1)[head.inv] > 1e-6
    N = N0 + np.where(moved[:, None], rot, 0); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    newnorm[head.pi] = N
    tree = cKDTree(head.V)
    for i, q in enumerate(P):
        if i == head.pi: continue
        Y = q['POSITION'].astype(np.float64); m = Y[:, 1] > 2.0
        if not m.any(): continue
        dist, idx = tree.query(Y[m], k=8)
        wt = np.exp(-(dist / 0.015) ** 2); fall = np.exp(-(dist[:, 0] / 0.03) ** 2)
        disp = (wt[..., None] * D[idx]).sum(1) / (wt.sum(1, keepdims=True) + 1e-12) * fall[:, None]
        if np.abs(disp).max() < 1e-6: continue
        Y2 = Y.copy(); Y2[m] += disp; newpos[i] = Y2
        print('  moved part', q['mat'], 'max', np.abs(disp).max().round(4))
    write(src, dst, newpos, newnorm)
