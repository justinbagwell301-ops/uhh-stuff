import struct,zlib,lzma,sys,os
def extract(path,outdir):
    f=open(path,'rb'); h=f.read(32)
    magic,vmaj,vmin,comp,tocl,tes,ntoc,bsz,flags=struct.unpack('>4sHH4sIIIII',h)
    print(magic,vmaj,vmin,comp,'toclen',tocl,'entsize',tes,'entries',ntoc,'block',bsz,'flags',flags)
    ents=[]
    for i in range(ntoc):
        e=f.read(tes); md5=e[:16]; bi=struct.unpack('>I',e[16:20])[0]
        us=int.from_bytes(e[20:25],'big'); off=int.from_bytes(e[25:30],'big'); ents.append((bi,us,off))
    nb=1
    while 256**nb<bsz: nb+=1
    nblocks=(tocl-32-tes*ntoc)//nb
    sizes=[int.from_bytes(f.read(nb),'big') for _ in range(nblocks)]
    def read(i):
        bi,us,off=ents[i]; f.seek(off); out=bytearray()
        while len(out)<us:
            cs=sizes[bi]; bi+=1
            if cs==0: out+=f.read(bsz); continue
            d=f.read(cs)
            if comp==b'zlib' and d[:1]==b'\x78':
                try: out+=zlib.decompress(d); continue
                except Exception: pass
            if comp==b'lzma':
                try: out+=lzma.decompress(d); continue
                except Exception: pass
            out+=d
        return bytes(out[:us])
    names=read(0).decode('utf8','replace').replace('\r','').split('\n')
    names=[n for n in names if n]
    print('files',len(names))
    for i,n in enumerate(names,1):
        p=os.path.join(outdir,n.lstrip('/'))
        os.makedirs(os.path.dirname(p),exist_ok=True)
        open(p,'wb').write(read(i))
    return names
if __name__=='__main__':
    ns=extract(sys.argv[1],sys.argv[2])
