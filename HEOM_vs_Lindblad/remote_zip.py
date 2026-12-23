# list remote zip contents by range requests
import urllib.request,zipfile,io,sys,collections
class R(io.RawIOBase):
    def __init__(s,u):
        r=urllib.request.Request(u,headers={'Range':'bytes=0-0'});x=urllib.request.urlopen(r,timeout=60)
        s.u=x.url;s.n=int(x.headers['Content-Range'].split('/')[1]);s.p=0
    def seekable(s):return True
    def readable(s):return True
    def tell(s):return s.p
    def seek(s,o,w=0):s.p=o if w==0 else (s.p+o if w==1 else s.n+o);return s.p
    def read(s,k=-1):
        if k<0:k=s.n-s.p
        if k==0:return b''
        d=urllib.request.urlopen(urllib.request.Request(s.u,headers={'Range':f'bytes={s.p}-{min(s.p+k,s.n)-1}'}),timeout=300).read();s.p+=len(d);return d
if __name__=='__main__':
    z=zipfile.ZipFile(R('https://ndownloader.figshare.com/files/'+sys.argv[1]));L=z.infolist()
    print(sys.argv[1],len(L));c=collections.Counter(i.filename.rsplit('/',1)[0] for i in L);print(c.most_common(12))
    for i in L[1:4]+L[-3:]:print(i.filename,i.file_size,i.compress_size,i.compress_type)
