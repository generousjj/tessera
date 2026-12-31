import glob,json,cv2 as cv,numpy as np,os,sys,pickle
from concurrent.futures import ProcessPoolExecutor as P
from scipy.ndimage import gaussian_filter1d
STEP=8;ALONG=24;DEPTH=14   # strip = 24 samples*6px along the edge, 14*5px into the fragment
def clean(bgr,m):
    "erase conservators' dark pencil ticks: thin, dark, unsaturated strokes"
    g=cv.cvtColor(bgr,cv.COLOR_BGR2GRAY);bh=cv.morphologyEx(g,cv.MORPH_BLACKHAT,np.ones((17,17),np.uint8))
    sat=bgr.max(2).astype(int)-bgr.min(2)
    t=((bh>35)&(sat<60)&(m>0)).astype(np.uint8);t=cv.dilate(t,np.ones((5,5),np.uint8))
    return cv.inpaint(bgr,t,5,cv.INPAINT_TELEA),t
def frag(path):
    a=cv.imread(path,-1);m=(a[:,:,3]>120).astype(np.uint8)
    x,y,w,h=cv.boundingRect(m);a=a[y:y+h,x:x+w];m=m[y:y+h,x:x+w]
    c=max(cv.findContours(m,0,1)[0],key=cv.contourArea)
    if cv.contourArea(c)<400:return None
    m=cv.drawContours(np.zeros_like(m),[c],-1,1,-1)&m
    bgr,t=clean(a[:,:,:3].copy(),m)
    # fill colour outwards / away from the worn 5px rim so sampling never sees background
    inner=cv.erode(m,np.ones((3,3),np.uint8),iterations=4,borderValue=0).astype(np.float32)
    if inner.sum()<100:inner=m.astype(np.float32)
    k=(0,0);num=cv.GaussianBlur(bgr.astype(np.float32)*inner[...,None],k,2.5);den=cv.GaussianBlur(inner,k,2.5)
    num2=cv.GaussianBlur(bgr.astype(np.float32)*inner[...,None],k,12);den2=cv.GaussianBlur(inner,k,12)
    img=np.where((den>.05)[...,None],num/np.maximum(den,1e-4)[...,None],num2/np.maximum(den2,1e-6)[...,None])
    lab=cv.cvtColor(np.clip(img,0,255).astype(np.float32)/255,cv.COLOR_BGR2LAB)/np.float32([50,40,40])-np.float32([1.2,0,0])
    p=c[:,0].astype(float);p=p if cv.contourArea(c,True)>0 else p[::-1]
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(np.vstack([p,p[:1]]),axis=0),axis=1))]
    n=max(12,int(s[-1]/2));tt=np.arange(n)*s[-1]/n
    q=np.stack([np.interp(tt,s,np.r_[v,v[0]]) for v in p.T],1);fine=gaussian_filter1d(q,1.5,axis=0,mode='wrap')
    sm=gaussian_filter1d(q,8,axis=0,mode='wrap');T=np.roll(sm,-2,0)-np.roll(sm,2,0);T/=np.linalg.norm(T,axis=1,keepdims=True)+1e-9
    N=np.stack([-T[:,1],T[:,0]],1) # inward for this orientation, checked below
    q2=np.clip((sm+N*6).astype(int),0,[w-1,h-1])
    if m[q2[:,1],q2[:,0]].mean()<.5:N=-N
    ii=np.arange(0,n,STEP//2);al=(np.arange(ALONG)-ALONG/2+.5)*3   # *2px = 6px spacing
    idx=(ii[:,None]+al[None].round().astype(int))%n
    base=sm[idx];nn=N[idx];d=np.arange(DEPTH)*5+5
    X=base[:,None]+nn[:,None]*d[None,:,None,None]          # M,D,A,2
    f=lambda im,b:cv.remap(im,X[...,0].reshape(len(ii),-1).astype(np.float32),X[...,1].reshape(len(ii),-1).astype(np.float32),cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT,borderValue=b).reshape(len(ii),DEPTH,ALONG,-1)
    col=f(lab.astype(np.float32),0);ins=f(m.astype(np.float32),0)
    strip=np.concatenate([col*ins,ins],-1).transpose(0,3,1,2).astype(np.float16)
    rel=fine[idx]-fine[ii][:,None];shape=np.stack([(rel*T[ii][:,None]).sum(-1),(rel*N[ii][:,None]).sum(-1)],1).astype(np.float32)/30
    # global paint histogram (Lab, 5x6x6)
    v=lab[inner>0];H=np.histogramdd(v,bins=(5,6,6),range=((-1.2,.8),(-.4,1.2),(-.6,1.2)))[0].ravel();H/=max(1,H.sum())
    return dict(strip=strip,shape=shape,pts=(fine[ii]+[x,y]).astype(np.float32),nrm=N[ii].astype(np.float32),hist=H.astype(np.float32),area=int(m.sum()),tick=float((t&m).sum()/m.sum()),box=(x,y,w,h))
def go(g):
    j=json.load(open(g+'/data.json'));o=[]
    for f in j['fragments']:
        r=frag(g+'/'+f['filename'][:-4]+'.png')
        if r:r.update(id=f['filename'][:-4],idx=f['idx'],group=os.path.basename(g));o.append(r)
    return os.path.basename(g),o,j.get('adjacency',[])
if __name__=='__main__':
    gs=[os.path.dirname(d) for d in sorted(glob.glob(sys.argv[1]+'/*/data.json'))];cv.setNumThreads(1)
    gs.sort(key=lambda g:-len(os.listdir(g)))
    with P(4) as p:R=list(p.map(go,gs))
    pickle.dump(R,open(sys.argv[2],'wb'));F=[f for r in R for f in r[1]]
    print(len(R),'groups',len(F),'frags',len({f['id'] for f in F}),'unique; windows',sum(len(f['pts']) for f in F),'ticks',np.mean([f['tick']>.002 for f in F]))
