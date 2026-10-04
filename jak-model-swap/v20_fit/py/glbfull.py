"""Load a single-mesh glb into python structures and write it back from scratch (add/remove prims, materials, images)."""
import json, struct, numpy as np, glb
DT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
CTYPE = {'POSITION':5126,'NORMAL':5126,'TEXCOORD_0':5126,'JOINTS_0':5121,'WEIGHTS_0':5126}
TYPE = {1:'SCALAR',2:'VEC2',3:'VEC3',4:'VEC4'}
def load(path):
    J, BIN = glb.read(path)
    prims=[]
    for pr in J['meshes'][0]['primitives']:
        a={k:glb.acc(J,BIN,v) for k,v in pr['attributes'].items()}
        prims.append({'attrs':a,'I':glb.acc(J,BIN,pr['indices']).astype(np.uint32),'mat':J['materials'][pr['material']]['name']})
    mats={}
    for m in J['materials']:
        ti=m['pbrMetallicRoughness']['baseColorTexture']['index']; im=J['images'][J['textures'][ti]['source']]
        bv=J['bufferViews'][im['bufferView']]; off=bv.get('byteOffset',0)
        mats[m['name']]={'json':m,'image':bytes(BIN[off:off+bv['byteLength']]),'image_name':im.get('name',m['name']),'mime':im['mimeType'],'sampler':J['textures'][ti].get('sampler',0)}
    return {'prims':prims,'mats':mats,'asset':J['asset'],'node':J['nodes'][0],'scene':J['scenes'][0],'samplers':J['samplers'],'mesh_name':J['meshes'][0].get('name')}
def save(M, path, generator=None):
    out=bytearray(); views=[]; accs=[]
    def add_view(data, target=None):
        while len(out)%4: out.extend(b'\0')
        v={'buffer':0,'byteOffset':len(out),'byteLength':len(data)}
        if target: v['target']=target
        out.extend(data); views.append(v); return len(views)-1
    def add_acc(arr, ctype, target):
        arr=np.ascontiguousarray(arr, dtype=DT[ctype]); n=1 if arr.ndim==1 else arr.shape[1]
        vi=add_view(arr.tobytes(), target)
        a={'bufferView':vi,'componentType':ctype,'count':int(arr.shape[0]),'type':TYPE[n]}
        if target==34962 and ctype==5126 and n==3: a['min']=arr.min(0).astype(float).tolist(); a['max']=arr.max(0).astype(float).tolist()
        accs.append(a); return len(accs)-1
    matnames=[]; 
    for p in M['prims']:
        if p['mat'] not in matnames: matnames.append(p['mat'])
    materials=[]; textures=[]; images=[]
    for i,name in enumerate(matnames):
        m=M['mats'][name]; mj=json.loads(json.dumps(m['json'])); mj['name']=name
        mj['pbrMetallicRoughness']['baseColorTexture']={'index':i}
        vi=add_view(m['image']); images.append({'name':m.get('image_name',name),'mimeType':m['mime'],'bufferView':vi})
        textures.append({'sampler':m.get('sampler',0),'source':i}); materials.append(mj)
    prims=[]
    for p in M['prims']:
        at={}
        for k in ('POSITION','NORMAL','TEXCOORD_0','JOINTS_0','WEIGHTS_0'):
            if k in p['attrs']: at[k]=add_acc(p['attrs'][k], CTYPE[k], 34962)
        ii=add_acc(np.asarray(p['I']).ravel(), 5125, 34963)
        prims.append({'attributes':at,'indices':ii,'material':matnames.index(p['mat']),'mode':4})
    while len(out)%4: out.extend(b'\0')
    asset=dict(M['asset']); 
    if generator: asset['generator']=generator
    mesh={'primitives':prims}
    if M.get('mesh_name'): mesh['name']=M['mesh_name']
    J={'asset':asset,'scene':0,'scenes':[M['scene']],'nodes':[M['node']],'meshes':[mesh],'materials':materials,'textures':textures,'images':images,
       'samplers':M['samplers'],'accessors':accs,'bufferViews':views,'buffers':[{'byteLength':len(out)}]}
    js=json.dumps(J,separators=(',',':')).encode(); js+=b' '*((4-len(js)%4)%4)
    with open(path,'wb') as fh:
        fh.write(struct.pack('<III',0x46546C67,2,12+8+len(js)+8+len(out)))
        fh.write(struct.pack('<II',len(js),0x4E4F534A)); fh.write(js); fh.write(struct.pack('<II',len(out),0x004E4942)); fh.write(bytes(out))
