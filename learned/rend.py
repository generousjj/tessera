import sys
import pickle,glob,os,numpy as np,cv2 as cv
from functools import lru_cache
S=pickle.load(open('prep/solved.pkl','rb'))
PATH={os.path.basename(p)[:-4]:p for p in glob.glob('solved/**/RPf_*.png',recursive=True)+glob.glob('open/**/RPf_*.png',recursive=True)}
@lru_cache(300)
def im(i):
    a=cv.imread(PATH[i],-1);x,y,w,h=cv.boundingRect((a[:,:,3]>120).astype(np.uint8));return a[y:y+h,x:x+w],x+1j*y
def comp(parts,scale=None,maxs=900,pad=40,mark=(),around=None):
    "parts: [(id,r,T)] world=r*pix+T"
    parts=[(i,r*BASE[i][0],r*BASE[i][1]+T) if i in BASE else (i,r,T) for i,r,T in parts];B=[]
    for i,r,T in parts:
        a,o=im(i);h,w=a.shape[:2];c=(np.array([0,w,w+1j*h,1j*h])+o)*r+T;B.append(c)
    q=np.concatenate(B if around is None else [B[k] for k in around]);lo=q.real.min()-pad+1j*(q.imag.min()-pad);W=q.real.max()+pad-lo.real;H=q.imag.max()+pad-lo.imag
    s=scale or min(2.,maxs/max(W,H));O=np.full((int(H*s),int(W*s),3),62,np.float32)
    for k,(i,r,T) in enumerate(parts):
        a,o=im(i);t=(o*r+T-lo)*s;M=np.float32([[r.real*s,-r.imag*s,t.real],[r.imag*s,r.real*s,t.imag]]);al=a[...,3:].astype(np.float32)/255;pm=np.dstack([a[...,:3]*al,al]).astype(np.float32)
        z=cv.warpAffine(pm,M,(O.shape[1],O.shape[0]),flags=cv.INTER_AREA if s<1 else cv.INTER_CUBIC);O=O*(1-z[...,3:])+z[...,:3]
        if k in mark:
            c=cv.findContours((z[...,3]>.5).astype(np.uint8),0,2)[0];O=O.copy();cv.drawContours(O,c,-1,(80,220,255),2)
    return O.clip(0,255).astype(np.uint8)
BASE=pickle.load(open('base.pkl','rb')) if os.path.exists('base.pkl') else {}
MEM={g:[f['id'] for f in fs] for g,fs,_ in S}
def fitimg(g,i,r,T,mark=True,**k):return comp([(m,1+0j,0j) for m in MEM[g]]+[(i,r,T)],mark=(len(MEM[g]),) if mark else (),**k)
def sheet(I,cols,cell=700,labels=None):
    o=[]
    for n,a in enumerate(I):
        s=min(cell/a.shape[0],cell/a.shape[1]);a=cv.resize(a,None,fx=s,fy=s,interpolation=cv.INTER_AREA);b=np.full((cell+34,cell,3),25,np.uint8);b[34:34+a.shape[0],:a.shape[1]]=a[:cell,:cell]
        if labels:cv.putText(b,labels[n],(8,24),0,.7,(255,255,255),2)
        o.append(b)
    while len(o)%cols:o.append(np.full_like(o[0],25))
    return np.vstack([np.hstack(o[k:k+cols]) for k in range(0,len(o),cols)])
def best():
    d={}
    for k in range(5):
        for x in pickle.load(open(f'out/asmopen_{k}.pkl','rb')):
            if (x[1],x[2]) not in d or x[0]>d[x[1],x[2]][0]:d[x[1],x[2]]=x
    return d
def get(d,n,p):
    return next(v for (a,b),v in d.items() if a.endswith(f'{n:05d}') and int(b[7:14])==p)
if __name__=='__main__':
    d=best();I=[];L=[]
    for n,p in((766,91),(937,111),(774,94),(774,91),(939,110),(914,110),(927,107),(912,107),(916,108),(694,75),(834,98),(691,79)):
        x=get(d,n,p);I.append(fitimg(x[2],x[1],x[3],x[4],maxs=700));L.append(f'{n} -> puzzle {p}  {x[0]:.2f}')
    cv.imwrite('fits1.jpg',sheet(I[:6],3,labels=L[:6]));cv.imwrite('fits2.jpg',sheet(I[6:],3,labels=L[6:]))
