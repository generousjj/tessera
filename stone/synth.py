"break whole carved walls into realistic loose blocks, so the matcher can learn joins whose answer is known"
import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree
from .blocks import describe
def noise(shape,s,rng):
    k=max(2,int(max(shape)/s)+3);return cv.resize(rng.standard_normal((k,k)).astype(np.float32),(max(shape),max(shape)),interpolation=cv.INTER_CUBIC)[:shape[0],:shape[1]]
def cells(H,W,kind,size,rng):
    y,x=np.mgrid[0:H,0:W].astype(np.float32)
    if kind=='masonry':                       # straight courses, varied block lengths, like temple walls
        h=size*.82;L=np.zeros((H,W),np.int32);n=1;y0=-rng.uniform(0,h*.5)
        while y0<H:
            hh=h*rng.uniform(.85,1.15);x0=-rng.uniform(0,size)
            while x0<W:
                w=size*rng.uniform(.85,1.9);a,b=int(max(0,y0)),int(max(0,x0));L[a:int(y0+hh),b:int(x0+w)]=n;n+=1;x0+=w
            y0+=hh
        w=1.5
    else:
        gy,gx=np.mgrid[0:H+size:size,0:W+size:size];p=np.c_[gx.ravel(),gy.ravel()]+rng.uniform(-.42,.42,(gx.size,2))*size;from scipy.spatial import cKDTree
        L=(cKDTree(p).query(np.c_[x.ravel(),y.ravel()],workers=1)[1]+1).reshape(H,W).astype(np.int32);w=9
    dx=noise((H,W),60,rng)*w+noise((H,W),18,rng)*w*.35;dy=noise((H,W),60,rng)*w+noise((H,W),18,rng)*w*.35
    return cv.remap(L.astype(np.float32),x+dx,y+dy,cv.INTER_NEAREST,borderMode=cv.BORDER_REPLICATE).astype(int)
def photo(z,alb,rng):
    "photograph of a block under its own light: sun angle, cast shadows, stains, soft sky light, camera noise"
    z=np.asarray(z,np.float32);az=rng.uniform(0,2*np.pi);el=np.radians(rng.uniform(14,55));k=float(rng.uniform(.9,1.6));f=cv.GaussianBlur(z,(0,0),rng.uniform(.8,1.6))*k;gx=cv.Sobel(f,cv.CV_32F,1,0)/8;gy=cv.Sobel(f,cv.CV_32F,0,1)/8;n=np.sqrt(1+gx*gx+gy*gy);l=np.array([np.cos(az)*np.cos(el),np.sin(az)*np.cos(el),np.sin(el)])
    d=np.clip((-gx*l[0]-gy*l[1]+l[2])/n,0,None);sh=np.zeros(z.shape,bool);H,W=z.shape
    for t in range(2,44,2):
        M=np.float32([[1,0,-np.cos(az)*t],[0,1,-np.sin(az)*t]]);sh|=cv.warpAffine(f,M,(W,H),borderMode=cv.BORDER_REPLICATE)-t*np.tan(el)>f+.3
    # light comes FROM (cos az, sin az): shadows fall the other way
    sh=cv.GaussianBlur((~sh).astype(np.float32),(0,0),1.);amb=rng.uniform(.15,.5);I=(d*sh*(1-amb)+amb*np.clip(1-.25*np.hypot(gx,gy),.4,1))*alb;I*=1+.12*noise(z.shape,50,rng)*rng.uniform(.3,1.4)+.05*noise(z.shape,9,rng)*rng.uniform(.3,1.4)
    return np.clip(I/np.percentile(I,97),0,1.15)**rng.uniform(.6,1)+rng.standard_normal(z.shape).astype(np.float32)*.012
def albedo(col,sh,rng):
    if col is not None and rng.random()<.6:
        c=cv.resize(col,(sh[1],sh[0]),interpolation=cv.INTER_AREA).astype(np.float32)/255;return .35+.65*c/max(.2,np.median(c[c>.02]) if (c>.02).any() else 1)
    return np.ones(sh,np.float32)*.8
def wall(i,data,kind,gap,lost,rng,camera='photo',pictures=False,size=250):
    """data: dict(z=height map, m=mask, c=grey picture or None). kind: 'masonry' or 'broken'. gap: missing stone in px (a block is about 250).
    returns name, blocks with their true position, and the list of true neighbours"""
    PHOTO,KEEP=camera=='photo',pictures;z,m=data['z'],data['m'];s=np.sqrt(2.6e6/max(1,m.sum()))*rng.uniform(.8,1.1);z=cv.resize(z,None,fx=s,fy=s,interpolation=cv.INTER_AREA)*s;m=cv.resize(m,(z.shape[1],z.shape[0]),interpolation=cv.INTER_NEAREST);m=cv.erode(m,np.ones((9,9),np.uint8));H,W=m.shape;ALB=albedo(data.get('c'),z.shape,rng) if PHOTO else None;L=cells(H,W,kind,size,rng);wear=noise((H,W),45,rng)*.5+noise((H,W),14,rng)*.3;o=[]
    for q in np.unique(L):
        b=(L==q);y,x=np.nonzero(b)
        if len(x)<12000:continue
        x0,x1,y0,y1=x.min(),x.max()+1,y.min(),y.max()+1;b=cv.copyMakeBorder((b[y0:y1,x0:x1]).astype(np.uint8),2,2,2,2,cv.BORDER_CONSTANT,value=0);dt=cv.distanceTransform(b,cv.DIST_L2,5)[2:-2,2:-2];wr=wear[y0:y1,x0:x1]
        k=(dt>np.maximum(1.5,gap/2*(1+wr*.9))).astype(np.uint8)&m[y0:y1,x0:x1]
        if k.sum()<.45*b.sum() or k.sum()<10000 or rng.random()<lost:continue
        zz=z[y0:y1,x0:x1].copy();fade=np.clip((dt-gap/2)/14,0,1);base=cv.GaussianBlur(zz,(0,0),14);zz=base+(zz-base)*(.35+.65*fade)+rng.standard_normal(zz.shape).astype(np.float32)*.05   # edges are the most worn part
        # turn the block by a random angle before measuring it, then map the outline back: nothing can lean on the pixel grid
        th=rng.uniform(0,360);c=((x1-x0)/2,(y1-y0)/2);R=cv.getRotationMatrix2D(c,th,1);D=int(np.hypot(x1-x0,y1-y0))+20;R[:,2]+=[D/2-c[0],D/2-c[1]];zr=cv.warpAffine(zz,R,(D,D),flags=cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE);kr=cv.warpAffine(k,R,(D,D),flags=cv.INTER_NEAREST);
        if PHOTO:
            al=cv.warpAffine(ALB[y0:y1,x0:x1],R,(D,D),flags=cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE);ph=photo(zr,al,rng);r=describe(ph.astype(np.float32),kr,gain=20)
            if r is not None and KEEP:r['img']=(cv.warpAffine(ph,cv.invertAffineTransform(R),(x1-x0,y1-y0)).clip(0,1)*255).astype(np.uint8);r['msk']=k
        else:r=describe(zr,kr)
        if r is None:continue
        Ri=cv.invertAffineTransform(R);r['pts']=(r['pts']@Ri[:,:2].T+Ri[:,2]+[x0,y0]).astype(np.float32);r['nrm']=(r['nrm']@Ri[:,:2].T).astype(np.float32);r['lines'][:,:2]=r['lines'][:,:2]@Ri[:,:2].T+Ri[:,2]+[x0,y0];r['lines'][:,2:4]=r['lines'][:,2:4]@Ri[:,:2].T+Ri[:,2]+[x0,y0];r.update(id=f'{i}_{q}',idx=len(o),group=i,turn=th,xy=(int(x0),int(y0)));o.append(r)
    ad=[]
    T=[cKDTree(r['pts']) for r in o]
    for a in range(len(o)):
        for b in range(a+1,len(o)):
            dd,j=T[b].query(o[a]['pts'],distance_upper_bound=gap+28);ok=np.isfinite(dd)
            if ok.sum()>=14 and ((o[a]['nrm'][ok]*o[b]['nrm'][j[ok]]).sum(1)<-.4).sum()>=12:ad.append((a,b))
    return i,o,ad
