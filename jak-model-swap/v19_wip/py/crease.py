import numpy as np
def dihedral(head, V, mask_v):
    fn = head.face_normals(V); E = head.E; EF = head.EF
    m = mask_v[E[:, 0]] & mask_v[E[:, 1]]
    c = np.einsum('ij,ij->i', fn[EF[m, 0]], fn[EF[m, 1]]).clip(-1, 1)
    return np.degrees(np.arccos(c)), E[m]
def report(head, V0, V, w, label=''):
    mask = w > 0.05
    a0, _ = dihedral(head, V0, mask); a1, E = dihedral(head, V, mask)
    d = a1 - a0
    print(f'{label} bend angle p99 {np.percentile(a1,99):.1f} (v18 {np.percentile(a0,99):.1f})  max {a1.max():.1f} (v18 {a0.max():.1f})  '
          f'edges sharper by >15deg: {(d>15).sum()}  >25deg: {(d>25).sum()}')
    return E[d > 15], d
