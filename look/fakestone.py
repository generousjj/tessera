"public-domain line drawing -> what a photo of that carving might look like, with the drawing as the answer"
import cv2 as cv,numpy as np
from stone.synth import noise
def make(d,rng):
    "d: ink 0-1 (1=line), square float32. returns photo 0-1, target lines 0-1"
    n=len(d);ink=(d>.45).astype(np.uint8);th=int(rng.integers(0,2));g=cv.dilate(ink,np.ones((2,2),np.uint8)) if th else ink
    # shapes inside closed outlines are raised, sunk or left flat; the outline itself is a cut
    N,L,st,_=cv.connectedComponentsWithStats((1-g).astype(np.uint8),connectivity=4);lev=np.zeros(N,np.float32);small=(st[:,4]<.12*n*n)&(st[:,4]>25);mode=rng.random();lev[small]=(1 if mode<.45 else -1 if mode<.85 else 0)*rng.uniform(.5,1.1,small.sum());h=lev[L];h[g>0]=cv.dilate(h*0+lev[L]*(g==0),np.ones((5,5)))[g>0]*.5
    s=rng.uniform(1,2.6);h=cv.GaussianBlur(h,(0,0),s)*rng.uniform(1.2,4)-cv.GaussianBlur(g.astype(np.float32),(0,0),rng.uniform(.8,1.7))*rng.uniform(1.3,5)
    wear=np.clip(.75+noise((n,n),rng.uniform(25,80),rng)*rng.uniform(.1,.45),.08,1.2);h=h*wear
    bad=noise((n,n),rng.uniform(18,60),rng)>rng.uniform(1.0,2.6);b=cv.GaussianBlur(bad.astype(np.float32),(0,0),2);h=h*(1-b)-b*(2+noise((n,n),7,rng)*rng.uniform(.5,2.2)+noise((n,n),2.5,rng)*.5)
    h+=noise((n,n),60,rng)*rng.uniform(0,3)+noise((n,n),12,rng)*rng.uniform(0,.5)+noise((n,n),3,rng)*rng.uniform(.03,.35)+cv.GaussianBlur(rng.standard_normal((n,n)).astype(np.float32),(0,0),.8)*rng.uniform(.05,.45)
    for _ in range(int(rng.integers(0,25))):x,y=rng.integers(0,n,2);cv.circle(h,(int(x),int(y)),int(rng.integers(1,4)),float(h[y,x]-rng.uniform(.8,3)),-1)
    h=cv.GaussianBlur(h.astype(np.float32),(0,0),.7);gx=cv.Sobel(h,cv.CV_32F,1,0)/8;gy=cv.Sobel(h,cv.CV_32F,0,1)/8;a=rng.uniform(0,2*np.pi) if rng.random()<.5 else rng.normal(-2.2,.6);el=rng.uniform(.25,.95);lx,ly,lz=np.cos(a)*np.cos(el),np.sin(a)*np.cos(el),np.sin(el);p=np.clip((-gx*lx-gy*ly+lz)/np.sqrt(1+gx*gx+gy*gy),0,None)
    k=int(rng.integers(2,9));sh=np.zeros_like(h)                                     # short cast shadows
    for q in range(1,k):sh=np.maximum(sh,cv.warpAffine(h,np.float32([[1,0,-lx*q],[0,1,-ly*q]]),(n,n),borderMode=cv.BORDER_REPLICATE)-h-q*np.tan(el)*1.0)
    p=p*(1-.75*np.clip(sh,0,1));alb=np.exp(noise((n,n),40,rng)*rng.uniform(0,.22)+noise((n,n),5,rng)*rng.uniform(0,.08));p=(rng.uniform(.05,.3)+p)*alb;p=cv.GaussianBlur(p.astype(np.float32),(0,0),rng.uniform(.4,1.3));p=(p-p.mean())/(p.std()+1e-3);p=p*rng.uniform(.05,.2)+rng.uniform(.3,.7);p+=rng.standard_normal((n,n))*rng.uniform(.002,.025)
    t=cv.dilate(ink,np.ones((2,2),np.uint8)).astype(np.float32)*(wear>.3)*(1-bad);return np.clip(p,0,1).astype(np.float32),t.astype(np.float32)
def norm(p,m=None):
    "remove slow light changes"
    w=np.ones_like(p) if m is None else m.astype(np.float32);bl=lambda q,s:cv.GaussianBlur(q*w,(0,0),s)/np.maximum(cv.GaussianBlur(w,(0,0),s),1e-3);l=bl(p,18);d=(p-l)*w;return d/(np.sqrt(bl(d*d,28))+.01)
class Plates:
    def __init__(s,files):s.f=files;s.c={}
    def crop(s,rng,n=192):
        from .walls import clean
        while True:
            i=int(rng.integers(len(s.f)))
            if i not in s.c:
                if len(s.c)>24:s.c.pop(next(iter(s.c)))
                try:s.c[i]=[(1-z).astype(np.float32) for z,m in clean(s.f[i]) if min(z.shape)>260]
                except Exception:s.c[i]=[]
            if not s.c[i]:continue
            z=s.c[i][int(rng.integers(len(s.c[i])))];f=rng.uniform(1.,2.3);k=int(n/f)+2
            if min(z.shape)<=k:continue
            y,x=int(rng.integers(z.shape[0]-k)),int(rng.integers(z.shape[1]-k));c=cv.resize(z[y:y+k,x:x+k],None,fx=f,fy=f,interpolation=cv.INTER_CUBIC)[:n,:n].clip(0,1)
            if c.shape!=(n,n) or not .02<(c>.45).mean()<.3:continue
            if cv.morphologyEx((c>.45).astype(np.uint8),cv.MORPH_OPEN,np.ones((9,9))).mean()>.015:continue
            if rng.random()<.5:c=c[:,::-1].copy()
            return c
