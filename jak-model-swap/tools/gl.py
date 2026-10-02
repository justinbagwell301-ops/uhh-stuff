from pygltflib import GLTF2
import numpy as np
def load(path):
    g=GLTF2().load(path); blob=g.binary_blob()
    def acc(i):
        a=g.accessors[i]; bv=g.bufferViews[a.bufferView]
        dt={5126:np.float32,5123:np.uint16,5121:np.uint8,5125:np.uint32}[a.componentType]
        n={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a.type]
        off=(bv.byteOffset or 0)+(a.byteOffset or 0); isz=np.dtype(dt).itemsize
        if bv.byteStride and bv.byteStride!=n*isz:
            raw=np.frombuffer(blob,np.uint8,count=bv.byteStride*a.count,offset=off).reshape(a.count,bv.byteStride)[:,:n*isz]
            out=raw.copy().view(dt).reshape(a.count,n)
        else: out=np.frombuffer(blob,dt,count=a.count*n,offset=off).reshape(a.count,n).copy()
        if a.normalized and dt!=np.float32: out=out.astype(np.float32)/np.iinfo(dt).max
        return out
    prims=[]
    for p in g.meshes[0].primitives:
        d=dict(mat=p.material,P=acc(p.attributes.POSITION),I=acc(p.indices).reshape(-1,3))
        if p.attributes.TEXCOORD_0 is not None: d['UV']=acc(p.attributes.TEXCOORD_0)
        if p.attributes.NORMAL is not None: d['N']=acc(p.attributes.NORMAL)
        if p.attributes.JOINTS_0 is not None: d['J']=acc(p.attributes.JOINTS_0); d['W']=acc(p.attributes.WEIGHTS_0)
        if p.attributes.COLOR_0 is not None: d['C']=acc(p.attributes.COLOR_0)
        prims.append(d)
    return g,prims,acc
