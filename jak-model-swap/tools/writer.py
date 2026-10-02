import json,struct,numpy as np
def write(src_json,blob,prims,out,generator,image_override=None):
    """prims: list of dict(P,N,UV,J,W,I,mat) ; images copied from src"""
    j=json.loads(json.dumps(src_json)); buf=bytearray(); bvs=[]; accs=[]
    def add(data,target=None):
        while len(buf)%4: buf.append(0)
        o=len(buf); b=data.tobytes(); buf.extend(b)
        bv={"buffer":0,"byteOffset":o,"byteLength":len(b)}
        if target: bv["target"]=target
        bvs.append(bv); return len(bvs)-1
    imgs=[]
    for im in src_json['images']:
        sbv=src_json['bufferViews'][im['bufferView']]
        d=np.frombuffer(blob[sbv['byteOffset']:sbv['byteOffset']+sbv['byteLength']],np.uint8)
        if image_override and len(imgs) in image_override: d=np.frombuffer(image_override[len(imgs)],np.uint8)
        im=dict(im); im['bufferView']=add(d); imgs.append(im)
    def acc(arr,ct,typ,target,minmax=False):
        a={"bufferView":add(arr,target),"componentType":ct,"count":len(arr),"type":typ}
        if minmax: a["min"]=arr.min(0).tolist(); a["max"]=arr.max(0).tolist()
        accs.append(a); return len(accs)-1
    P_=[]
    for p in prims:
        W=p['W'].astype(np.float32); W/=W.sum(1,keepdims=True)
        Nn=np.asarray(p['N'],np.float64); ln=np.linalg.norm(Nn,axis=1,keepdims=True)
        p['N']=np.where(ln>1e-6,Nn/np.maximum(ln,1e-12),[0.0,0.0,1.0])
        at={"POSITION":acc(p['P'].astype(np.float32),5126,"VEC3",34962,True),"NORMAL":acc(p['N'].astype(np.float32),5126,"VEC3",34962),
            "TEXCOORD_0":acc(p['UV'].astype(np.float32),5126,"VEC2",34962),"JOINTS_0":acc(p['J'].astype(np.uint8),5121,"VEC4",34962),
            "WEIGHTS_0":acc(W,5126,"VEC4",34962)}
        P_.append({"mode":4,"attributes":at,"indices":acc(p['I'].astype(np.uint32).ravel(),5125,"SCALAR",34963),"material":p['mat']})
    while len(buf)%4: buf.append(0)
    j['images']=imgs; j['bufferViews']=bvs; j['accessors']=accs; j['meshes'][0]['primitives']=P_
    j['buffers']=[{"byteLength":len(buf)}]; j['asset']['generator']=generator
    js=json.dumps(j,separators=(',',':')).encode()
    while len(js)%4: js+=b' '
    out_b=struct.pack('<III',0x46546C67,2,12+8+len(js)+8+len(buf))+struct.pack('<II',len(js),0x4E4F534A)+js+struct.pack('<II',len(buf),0x004E4942)+bytes(buf)
    open(out,'wb').write(out_b); return len(out_b)
