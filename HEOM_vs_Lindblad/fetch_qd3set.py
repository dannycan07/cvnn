"""Stream selected QD3SET-1 trajectories from Figshare; keep first 2 ps on a 5 fs grid (401 steps)."""
import sys,re,io,os,zlib,struct,json,time,zipfile,urllib.request
import numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from remote_zip import R
UID={'FMO3':'38872137','FMO4':'38872146','FMO6':'38872206'}
def pars(n): return tuple(float(x) for x in re.search(r'initial-(\d+)_gamma-([\d.]+)_lambda-([\d.]+)_temp-([\d.]+)\.npy',n).groups())
def listing(tag):
    r=R('https://ndownloader.figshare.com/files/'+UID[tag]); z=zipfile.ZipFile(r)
    return {pars(i.filename)[1:]:i for i in z.infolist() if i.filename.endswith('.npy') and '__MACOSX' not in i.filename and pars(i.filename)[0]==1}
class Url:
    def __init__(s,tag): s.o='https://ndownloader.figshare.com/files/'+UID[tag]; s.t=0; s.u=None
    def get(s,a,b):
        for k in range(6):
            try:
                if s.u is None or time.time()-s.t>5: 
                    x=urllib.request.urlopen(urllib.request.Request(s.o,headers={'Range':'bytes=0-0'}),timeout=60); s.u=x.url; s.t=time.time()
                d=urllib.request.urlopen(urllib.request.Request(s.u,headers={'Range':f'bytes={a}-{b}'}),timeout=300).read()
                if len(d)==b-a+1: return d
            except Exception as e: err=e; s.u=None; time.sleep(2**k)
        raise RuntimeError(err)
def one(url,i,stride):
    h=url.get(i.header_offset,i.header_offset+29); n,m=struct.unpack('<HH',h[26:30]); s=i.header_offset+30+n+m; end=s+i.compress_size-1
    do=zlib.decompressobj(-15); buf=b''; pos=s; need=None; ch=1<<20 if stride==1 else i.compress_size
    while True:
        d=url.get(pos,min(pos+ch-1,end)); pos+=len(d); buf+=do.decompress(d)
        if need is None:
            f=io.BytesIO(buf); v=np.lib.format.read_magic(f); shp,fo,dt=np.lib.format.read_array_header_1_0(f); off=f.tell(); assert not fo,(shp,fo)
            need=off+400*stride*shp[1]*dt.itemsize+shp[1]*dt.itemsize
        if len(buf)>=need: break
        assert pos<=end,'short'
    full=pos>end
    if full: assert zlib.crc32(buf)==i.CRC,'crc'
    a=np.frombuffer(buf[off:need],dtype=dt).reshape(-1,shp[1])[::stride]; assert a.shape[0]==401
    return a.copy(),shp,str(dt)
if __name__=='__main__':
    tag,stride,out=sys.argv[1],int(sys.argv[2]),sys.argv[3]; lim=int(sys.argv[4]) if len(sys.argv)>4 else None
    L=listing(tag); keys=sorted(L)
    if tag!='FMO3':
        o=listing('FMO6' if tag=='FMO4' else 'FMO4'); keys=[k for k in keys if k in o]
    print(tag,'site-1 files',len(L),'selected',len(keys),flush=True); keys=keys[:lim]
    os.makedirs(out+'.d',exist_ok=True); url=Url(tag)
    def job(k):
        p=f'{out}.d/{k[0]}_{k[1]}_{k[2]}.npy'
        if not os.path.exists(p):
            a,shp,dt=one(Url(tag),L[k],stride); np.save(p+'.tmp.npy',a); os.rename(p+'.tmp.npy',p)
            if k==keys[0]: print(shp,dt,flush=True)
        return np.load(p)
    t=time.time()
    with ThreadPoolExecutor(6) as ex: A=list(ex.map(job,keys))
    np.savez(out+'.npz',x=np.array(A),keys=np.array(keys)); print('done',np.array(A).shape,round(time.time()-t),'s')
