"""get public-domain drawings of whole Egyptian walls and break them into blocks: python -m look.walls"""
import argparse,glob,os,pickle,re,time,urllib.request
from multiprocessing import get_context
import cv2 as cv
import numpy as np
from stone import synth
from . import signs
from .render import U,small
H='https://edoc3.bibliothek.uni-halle.de'
VOLS='tw35 tw36 tw37 tw38 tw49 tw23 tw24'.split()     # New Kingdom, Ptolemaic and Old Kingdom walls
FONTURL='https://raw.githubusercontent.com/notofonts/notofonts.github.io/main/fonts/NotoSansEgyptianHieroglyphs/hinted/ttf/NotoSansEgyptianHieroglyphs-Regular.ttf'
def get(u):return urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'research-script/1.0'}),timeout=90).read()
def fetch(d,font,limit=None):
    "Lepsius, Denkmaeler aus Aegypten und Aethiopien (1849-59, public domain), scanned by ULB Halle. one plate at a time, gently"
    if not os.path.exists(font):os.makedirs(os.path.dirname(font) or '.',exist_ok=True);open(font,'wb').write(get(FONTURL))
    n=len(glob.glob(d+'/*.jpg'))
    for v in VOLS:
        if limit and n>=limit:return
        t=get(f'{H}/lepsius/BlaetterFrame-{v}-i.htm').decode('latin1');p=re.search(r'pfad="([^"]+)"',t)[1]
        for x in re.findall(r'"(\d{6,}\w*\.jpg)"',t.split('new Array')[1].split(')')[0]):
            f=f'{d}/{x}'
            if os.path.exists(f):continue
            if limit and n>=limit:return
            try:b=get(H+p+x);open(f+'.part','wb').write(b);os.replace(f+'.part',f);n+=1
            except Exception as e:print('skipped',x,e,flush=True)
            time.sleep(.5)
        print(v,n,'plates',flush=True)
def smash(z,m,rng):
    "break one wall six ways. z: ink on white 0-1, m: where there is wall. returns lists of blocks: picture, mask, x, y in cells"
    out=[]
    for v in range(6):
        s=rng.uniform(.85,1.18);Z=cv.resize(z,None,fx=s,fy=s,interpolation=cv.INTER_AREA);M=cv.resize(m,(Z.shape[1],Z.shape[0]),interpolation=cv.INTER_NEAREST);H,W=M.shape
        if W>2600:a_=int(rng.integers(0,W-2600));Z,M=Z[:,a_:a_+2600],M[:,a_:a_+2600]
        if H>2000:a_=int(rng.integers(0,H-2000));Z,M=Z[a_:a_+2000],M[a_:a_+2000]
        if rng.random()<.5:Z,M=Z[:,::-1].copy(),M[:,::-1].copy()
        H,W=M.shape;kind=('strips','strips','strips','masonry','broken','strips')[v];L=synth.cells(H,W,kind,rng.uniform(190,300),rng);B=[]
        for q in np.unique(L):
            b=(L==q)&(M>0)
            if b.sum()<14000:continue
            y,x=np.nonzero(b);x0,x1,y0,y1=x.min(),x.max()+1,y.min(),y.max()+1;k=np.pad(b[y0:y1,x0:x1].astype(np.uint8),2);dt=cv.distanceTransform(k,cv.DIST_L2,5)[2:-2,2:-2];sh=dt.shape
            # each block loses its own share of the edge
            er=np.clip(rng.uniform(1,9)+synth.noise(sh,55,rng)*rng.uniform(1,7)+synth.noise(sh,14,rng)*2,0,40);k=(dt>er).astype(np.uint8);n,K,st,_=cv.connectedComponentsWithStats(k)
            if n<2:continue
            k=(K==1+st[1:,4].argmax()).astype(np.uint8)
            if k.sum()<11000:continue
            zz=Z[y0:y1,x0:x1].copy();D=cv.distanceTransform(np.pad(k,1),cv.DIST_L2,5)[1:-1,1:-1];band=np.clip(rng.uniform(0,14)+synth.noise(sh,70,rng)*rng.uniform(5,26)+synth.noise(sh,16,rng)*5,0,90);bad=D<band
            if rng.random()<.35:bad|=synth.noise(sh,90,rng)>rng.uniform(1.1,2)
            zz=np.where(bad,1-synth.hatch(sh,rng)*rng.uniform(.5,1),zz)
            if rng.random()<.6:zz=np.where(D<rng.uniform(1,3),.15,zz)
            # the draughtsman's alignment of a loose block is never perfect
            th=rng.normal(0,1.2);R=cv.getRotationMatrix2D((sh[1]/2,sh[0]/2),th,rng.uniform(.985,1.015));px,py=rng.integers(0,U,2);R[:,2]+=[px,py];size=(sh[1]+U,sh[0]+U);zz=cv.warpAffine(zz.astype(np.float32),R,size,borderValue=1);k=cv.warpAffine(k,R,size,flags=cv.INTER_NEAREST);i,mm_=small(zz,k);B.append((i,mm_,(x0-px)/U,(y0-py)/U))
        if len(B)>5:out.append(B)
    return out
def sheet(t):
    "brightness of the bare paper: a smooth surface fitted to the brightest parts"
    h,w=t.shape;y,x=np.mgrid[:h,:w];x=(x/w-.5).ravel();y=(y/h-.5).ravel();A=np.c_[np.ones(len(x)),x,y,x*x,y*y,x*y,x**3,y**3];v=t.ravel();k=v>np.percentile(v,55)
    for _ in range(12):c=np.linalg.lstsq(A[k],v[k],rcond=None)[0];r=v-A@c;k=(r>-2.5)&(r<8)
    return (A@c).reshape(h,w)
def clean(p):
    "engraved plate to ink on white: remove the grey tint, keep each drawn panel that is big and busy enough"
    a=cv.imread(p,0);h,w=a.shape;b=cv.resize(cv.medianBlur(cv.resize(a,None,fx=.25,fy=.25,interpolation=cv.INTER_AREA),21),(w,h)).astype(np.float32);z=np.clip(a/np.maximum(b,60),0,1);z=1-np.clip((1-z-.05)*2.2,0,1)
    E=lambda n:cv.getStructuringElement(cv.MORPH_RECT,(n,n));t=cv.resize(a,(w//8,h//8),interpolation=cv.INTER_AREA);t=cv.GaussianBlur(t,(0,0),1).astype(np.float32);page=sheet(cv.medianBlur(t.astype(np.uint8),5).astype(np.float32));d_=page-t;th=cv.threshold(np.clip(d_[(d_>-3)&(d_<40)]*6,0,255).astype(np.uint8),0,255,cv.THRESH_OTSU)[0]/6;k=(d_>np.clip(th,4,9)).astype(np.uint8);k=cv.morphologyEx(cv.morphologyEx(cv.copyMakeBorder(k,20,20,20,20,cv.BORDER_CONSTANT,value=0),cv.MORPH_CLOSE,E(3)),cv.MORPH_OPEN,E(13))[20:-20,20:-20];n,L,st,_=cv.connectedComponentsWithStats(k);o=[]
    for q in range(1,n):
        x,y,W,H,A=st[q]
        if A<1500 or min(W,H)<26 or A<.45*W*H:continue            # captions, small details
        m=(L[y:y+H,x:x+W]==q).astype(np.uint8);c=cv.findContours(m,0,2)[0];m=cv.erode(cv.drawContours(np.zeros_like(m),c,-1,1,-1),E(3));X,Y,W,H=x*8,y*8,W*8,H*8;zz=z[Y:Y+H,X:X+W];m=cv.resize(m,(zz.shape[1],zz.shape[0]),interpolation=cv.INTER_NEAREST);d=(zz[m>0]<.6).mean()
        if .025<d<.45:o.append((zz,m))
    return o
def panels(p):
    try:return clean(p)
    except Exception as e:print(p,repr(e)[:100],flush=True);return []
G=None
def go(a):
    "one plate (or a made-up inscription when p is None) -> broken walls"
    global G
    p,seed,n=a;rng=np.random.default_rng(seed);cv.setNumThreads(1);V=[]
    if p is None:G=G or signs.signs()[0];V=smash(signs.wall(G,rng),np.ones((1900,2400),np.uint8),rng);return 'signs',[V[i] for i in rng.permutation(len(V))[:n]]
    for z,m in panels(p):
        s=max(float(rng.choice([1.,1.35,1.8,2.3])),900/max(z.shape));s=min(s,np.sqrt(1.2e7/z.size));zz=cv.resize(z,None,fx=s,fy=s,interpolation=cv.INTER_CUBIC).clip(0,1);mm=cv.resize(m,(zz.shape[1],zz.shape[0]),interpolation=cv.INTER_NEAREST)
        if rng.random()<.5:zz=1-np.clip((1-zz)*rng.uniform(1,1.8),0,1)
        o=smash(zz,mm,rng);V+=[o[i] for i in rng.permutation(len(o))[:n]]
    return os.path.basename(p)[:-4],V
def main():
    a=argparse.ArgumentParser(prog='python -m look.walls',description='download public-domain wall drawings and break them into blocks');a.add_argument('--work',default='work');a.add_argument('--rounds',type=int,default=4);a.add_argument('--jobs',type=int,default=os.cpu_count());a.add_argument('--limit',type=int);a=a.parse_args();D=f'{a.work}/plates';os.makedirs(D,exist_ok=True);fetch(D,signs.FONT,a.limit)
    P=sorted(glob.glob(f'{D}/*.jpg'))[:a.limit];J=[(p,1000*r+i,4) for r in range(a.rounds) for i,p in enumerate(P)]+[(None,10**6+i,5) for i in range(max(2,len(P)*a.rounds//3))]
    with get_context('spawn').Pool(a.jobs) as W:
        V=[]
        for k,(f,o) in enumerate(W.imap_unordered(go,J)):
            V+=[(f,b) for b in o if len(b)>5]
            if k%200==199:print(k+1,'of',len(J),'walls broken,',len(V),'views',flush=True)
    pickle.dump(V,open(f'{a.work}/views.tmp','wb'));os.replace(f'{a.work}/views.tmp',f'{a.work}/views.pkl');print(len(V),'views',sum(len(b) for _,b in V),'blocks')
if __name__=='__main__':main()
