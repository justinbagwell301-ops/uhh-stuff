import json, struct, numpy as np
CT={5120:np.int8,5121:np.uint8,5122:np.int16,5123:np.uint16,5125:np.uint32,5126:np.float32}
NC={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}
def read(p):
    b=open(p,'rb').read(); L=struct.unpack('<I',b[12:16])[0]; J=json.loads(b[20:20+L])
    o=20+L; bl=struct.unpack('<I',b[o:o+4])[0]; BIN=bytearray(b[o+8:o+8+bl])
    def acc(i):
        a=J['accessors'][i]; bv=J['bufferViews'][a['bufferView']]
        off=bv.get('byteOffset',0)+a.get('byteOffset',0); n=NC[a['type']]; dt=np.dtype(CT[a['componentType']])
        return np.frombuffer(bytes(BIN[off:off+a['count']*n*dt.itemsize]),dt).reshape(a['count'],n).copy()
    def put(i,arr):
        a=J['accessors'][i]; bv=J['bufferViews'][a['bufferView']]
        off=bv.get('byteOffset',0)+a.get('byteOffset',0); dt=np.dtype(CT[a['componentType']])
        data=np.ascontiguousarray(arr,dtype=dt).tobytes(); assert len(data)==a['count']*NC[a['type']]*dt.itemsize
        BIN[off:off+len(data)]=data
        if 'min' in a: a['min']=np.asarray(arr).min(0).tolist(); a['max']=np.asarray(arr).max(0).tolist()
    return J,BIN,acc,put
def write(p,J,BIN,generator=None):
    if generator: J['asset']['generator']=generator
    js=json.dumps(J,separators=(',',':')).encode()
    while len(js)%4: js+=b' '
    blob=bytes(BIN)
    while len(blob)%4: blob+=b'\0'
    J['buffers'][0]['byteLength']=len(BIN)
    out=struct.pack('<III',0x46546C67,2,12+8+len(js)+8+len(blob))+struct.pack('<II',len(js),0x4E4F534A)+js+struct.pack('<II',len(blob),0x004E4942)+blob
    open(p,'wb').write(out)
