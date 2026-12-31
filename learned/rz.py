"read single files out of a remote zip with range requests"
import urllib.request as U,zipfile,io,time,sys
class R(io.RawIOBase):
    def __init__(s,u,size,blk=1<<20):s.u,s.n,s.p,s.b,s.c=u,size,0,blk,{};s.got=0
    def seekable(s):return True
    def readable(s):return True
    def tell(s):return s.p
    def seek(s,o,w=0):s.p=o+(0,s.p,s.n)[w];return s.p
    def get(s,a,b):
        for t in range(6):
            try:
                r=U.urlopen(U.Request(s.u,headers={'Range':f'bytes={a}-{b-1}'}),timeout=60)
                assert r.status==206;d=r.read();s.got+=len(d);return d
            except Exception as e:
                if t==5:raise
                print('retry',e,file=sys.stderr);time.sleep(12)
    def read(s,n=-1):
        n=s.n-s.p if n<0 else min(n,s.n-s.p)
        if n<=0:return b''
        if n>s.b:d=s.get(s.p,s.p+n);s.p+=n;return d
        k=s.p//s.b;o=b''
        while len(o)<n:
            if k not in s.c:
                if len(s.c)>40:s.c.clear()
                s.c[k]=s.get(k*s.b,min(s.n,(k+1)*s.b))
            st=s.p+len(o)-k*s.b;o+=s.c[k][st:st+n-len(o)];k+=1
        s.p+=n;return o
import json
def openz(name,rec='15800029'):
    j=json.load(open(f'dl/r3/{rec}.json'));f=[f for f in j['files'] if f['key']==name][0];return zipfile.ZipFile(R(f'https://zenodo.org/api/records/{rec}/files/{name}/content',f['size']))
if __name__=='__main__':
    for n in('3D_OPEN_DISCOVERY_.zip','3D_SOLVED.zip'):
        z=openz(n);I=z.infolist();json.dump([(i.filename,i.file_size,i.compress_size) for i in I],open(f'dl/r3/{n}.idx','w'));print(n,len(I));[print(' ',i.filename,round(i.file_size/1e6,1),round(i.compress_size/1e6,1)) for i in I[:14]]
