import json,struct,numpy as np
CT={5120:np.int8,5121:np.uint8,5122:np.int16,5123:np.uint16,5125:np.uint32,5126:np.float32}
NC={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}
def read(p):
    b=open(p,'rb').read(); L=struct.unpack('<I',b[12:16])[0]
    J=json.loads(b[20:20+L]); o=20+L; BL=struct.unpack('<I',b[o:o+4])[0]; BIN=b[o+8:o+8+BL]
    return J,BIN
def acc(J,BIN,i):
    a=J['accessors'][i]; bv=J['bufferViews'][a['bufferView']]
    dt=CT[a['componentType']]; n=NC[a['type']]; off=bv.get('byteOffset',0)+a.get('byteOffset',0)
    stride=bv.get('byteStride',0); isz=np.dtype(dt).itemsize*n
    if stride and stride!=isz:
        raw=np.frombuffer(BIN,np.uint8,count=stride*(a['count']-1)+isz,offset=off)
        out=np.lib.stride_tricks.as_strided(raw,(a['count'],isz),(stride,1)).copy().view(dt)
        return out.reshape(a['count'],n) if n>1 else out.ravel()
    arr=np.frombuffer(BIN,dt,count=a['count']*n,offset=off).copy()
    return arr.reshape(a['count'],n) if n>1 else arr
def prims(p):
    J,BIN=read(p); out=[]
    for pr in J['meshes'][0]['primitives']:
        d={k:acc(J,BIN,v) for k,v in pr['attributes'].items()}
        d['I']=acc(J,BIN,pr['indices']).reshape(-1,3).astype(np.int64)
        d['mat']=J['materials'][pr['material']]['name']
        out.append(d)
    return J,BIN,out
def image(J,BIN,mat_name):
    import cv2
    m=[m for m in J['materials'] if m['name']==mat_name][0]
    ti=m['pbrMetallicRoughness']['baseColorTexture']['index']; im=J['images'][J['textures'][ti]['source']]
    bv=J['bufferViews'][im['bufferView']]; off=bv.get('byteOffset',0)
    return cv2.imdecode(np.frombuffer(BIN[off:off+bv['byteLength']],np.uint8),cv2.IMREAD_COLOR)
