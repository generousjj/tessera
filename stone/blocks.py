"read a block (scan or photo) and describe its edges"
import os
import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d
STEP=8;ALONG=24;DEPTH=14;SIZE=255.      # blocks are resized so the typical one is SIZE px across
MESH=('.glb','.gltf','.obj','.ply','.stl');PHOTO=('.png','.jpg','.jpeg','.tif','.tiff','.webp')
def linecore(lab,k,x=0,y=0,x0=60,cmin=5.):
    "lab: any 3-channel float image; k: usable mask"
    S=cv.GaussianBlur(lab,(0,0),2.2);o=[]
    # vote with weighted Hough on the strongest colour gradient of any channel
    gx=cv.Sobel(S,cv.CV_32F,1,0);gy=cv.Sobel(S,cv.CV_32F,0,1);mg=np.hypot(gx,gy);c=mg.argmax(2);I=np.indices(c.shape);g=mg[I[0],I[1],c]*k
    e=np.zeros(c.shape,np.uint8);G=cv.normalize(g,None,0,255,cv.NORM_MINMAX) if g.max()>0 else g
    X,Y=gx[I[0],I[1],c],gy[I[0],I[1],c];m0=mg[I[0],I[1],c]+1e-6;ux=np.round(X/m0).astype(int);uy=np.round(Y/m0).astype(int);H,W=c.shape
    q=lambda s:g[(I[0]+s*uy).clip(0,H-1),(I[1]+s*ux).clip(0,W-1)]
    ey,ex=np.nonzero((g>8)&(g>=q(1))&(g>=q(-1)))
    if len(ex)<40:return []
    E=np.c_[ex,ey].astype(float);an=np.degrees(np.arctan2(Y[ey,ex],X[ey,ex]))%180;wt=np.minimum(g[ey,ex],40)**.5;al=np.ones(len(E),bool);rm=int(np.hypot(H,W))+4
    J=np.arange(-6,7);T=(an.round().astype(int)[:,None]+J)%180;tr=np.radians(T);rho=(E[:,:1]*np.cos(tr)+E[:,1:]*np.sin(tr)+rm)/3;V0=T*(2*rm//3+3)+rho.round().astype(int);nb=180*(2*rm//3+3)
    vw=wt[:,None]*np.exp(-J**2/18.);out=[];V=np.bincount(V0.ravel(),vw.ravel(),nb)
    for _ in range(45):
        b_=int(V.argmax())
        if V[b_]<60:break
        th=np.radians(b_//(2*rm//3+3));r0=(b_%(2*rm//3+3))*3-rm;nn=np.array([np.cos(th),np.sin(th)]);p=nn*r0;ok=False
        for tol in(4,3.5,3):
            f=al&(abs((E-p)@nn)<tol)&(abs((an-np.degrees(np.arctan2(nn[1],nn[0]))+90)%180-90)<14)
            if f.sum()<25:break
            u=np.array([-nn[1],nn[0]]);t=(E[f]-p)@u;o_=np.argsort(t);t=t[o_];cut=np.flatnonzero(np.diff(t)>40);st=np.r_[0,cut+1];en=np.r_[cut,len(t)-1];k_=int(np.argmax(t[en]-t[st]));sel=np.flatnonzero(f)[o_[st[k_]:en[k_]+1]];z=E[sel]
            if len(z)<25:break
            cc=z.mean(0);v=np.linalg.svd(z-cc,full_matrices=False)[2][0];nn=np.array([-v[1],v[0]]);p=cc;ok=True
        kill=al&(abs((E-p)@nn)<4) if ok else (al&(V0==b_).any(1))
        if ok:
            t=(z-cc)@v;kill&=((E-cc)@v>t.min()-5)&((E-cc)@v<t.max()+5);p0,p1=cc+v*t.min(),cc+v*t.max();ln=np.ptp(t);dens=len(np.unique(t.round()))/max(1,ln);rms=np.sqrt(np.mean(((z-cc)@nn)**2))
            if ln>=x0 and dens>.42 and rms<1.9:
                tt=np.linspace(.04,.96,25)[:,None]*(p1-p0)+p0;sm=lambda d:lab[(tt+nn*d)[:,1].astype(int).clip(0,H-1),(tt+nn*d)[:,0].astype(int).clip(0,W-1)]
                ds=(sm(5)+sm(7))/2-(sm(-5)+sm(-7))/2;step=np.median(ds,0);con=np.linalg.norm(step);coh=(ds@step>0).mean() if con>0 else 0
                # step sign convention: + side is (-dy,dx) of p0->p1
                if con>cmin and coh>.72:
                    if v@(p1-p0)<0:step=-step
                    out.append(np.r_[p0+[x,y],p1+[x,y],ln,step])
        if not kill.any():kill=al&(V0==b_).any(1)
        if not kill.any():break
        V-=np.bincount(V0[kill].ravel(),vw[kill].ravel(),nb);al&=~kill
        if len(out)>=18:break
    return out
def channels(z,m):
    "carving height at two scales plus slope; scan tilt and wall curvature removed. all rotation-free"
    mf=m.astype(np.float32);bl=lambda q,s:cv.GaussianBlur(q*mf,(0,0),s)/np.maximum(cv.GaussianBlur(mf,(0,0),s),1e-3)
    f=bl(z,1.6);a=f-bl(z,16);b=bl(z,3)-bl(z,45);gx=cv.Sobel(f,cv.CV_32F,1,0)/8;gy=cv.Sobel(f,cv.CV_32F,0,1)/8;g=np.hypot(gx,gy);e=cv.erode(m,np.ones((7,7),np.uint8))>0
    e=e if e.sum()>50 else m>0;sc=lambda q:q/(np.sqrt(np.mean(np.clip(q[e],*np.percentile(q[e],[2,98]))**2))+1e-4)
    return np.dstack([np.clip(sc(a),-4,4)/1.6,np.clip(sc(b),-4,4)/1.6,np.clip(sc(g),0,4)/1.6-.5]).astype(np.float32)
def describe(z,m,x0=0,y0=0,gain=1):
    "z: carving height in px, or photo brightness 0-1 with gain=20. m: mask. returns edge strips, outline, straight lines"
    m=m.astype(np.uint8);x,y,w,h=cv.boundingRect(m);p=6;m=cv.copyMakeBorder(m[y:y+h,x:x+w],p,p,p,p,cv.BORDER_CONSTANT,value=0);z=cv.copyMakeBorder(z[y:y+h,x:x+w],p,p,p,p,cv.BORDER_REPLICATE);x-=p;y-=p;h,w=m.shape
    c=max(cv.findContours(m,0,1)[0],key=cv.contourArea)
    if cv.contourArea(c)<9000:return None
    m=cv.drawContours(np.zeros_like(m),[c],-1,1,-1)&m;z=z-np.median(z[m>0]);im=channels(np.where(m>0,z,0).astype(np.float32)*gain,m)
    L=np.array(linecore(im*18,cv.erode(m,np.ones((3,3),np.uint8),iterations=5).astype(np.float32),x,y) ,float).reshape(-1,8)
    P=c[:,0].astype(float);P=P if cv.contourArea(c,True)>0 else P[::-1];s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(np.vstack([P,P[:1]]),axis=0),axis=1))];n=max(12,int(s[-1]/2));tt=np.arange(n)*s[-1]/n
    q=np.stack([np.interp(tt,s,np.r_[v,v[0]]) for v in P.T],1);fine=gaussian_filter1d(q,1.5,axis=0,mode='wrap');sm=gaussian_filter1d(q,8,axis=0,mode='wrap');T=np.roll(sm,-2,0)-np.roll(sm,2,0);T/=np.linalg.norm(T,axis=1,keepdims=True)+1e-9;N=np.stack([-T[:,1],T[:,0]],1);q2=np.clip((sm+N*6).astype(int),0,[w-1,h-1])
    if m[q2[:,1],q2[:,0]].mean()<.5:N=-N
    ii=np.arange(0,n,STEP//2);al=(np.arange(ALONG)-ALONG/2+.5)*3;idx=(ii[:,None]+al[None].round().astype(int))%n;d=np.arange(DEPTH)*5+5;X=sm[idx][:,None]+N[idx][:,None]*d[None,:,None,None]
    f=lambda I,b:cv.remap(I,X[...,0].reshape(len(ii),-1).astype(np.float32),X[...,1].reshape(len(ii),-1).astype(np.float32),cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT,borderValue=b).reshape(len(ii),DEPTH,ALONG,-1)
    ins=f(m.astype(np.float32),0);strip=np.concatenate([f(im,0)*ins,ins],-1).transpose(0,3,1,2).astype(np.float16)
    # second, wider look: a straight window 150 px deep and wide
    al2=(np.arange(ALONG)-ALONG/2+.5)*6.6;d2=np.arange(DEPTH)*11+6;X=sm[ii][:,None,None]+T[ii][:,None,None]*al2[None,None,:,None]+N[ii][:,None,None]*d2[None,:,None,None];im2=cv.GaussianBlur(im,(0,0),2.5);ins=f(m.astype(np.float32),0);strip=np.concatenate([strip,np.concatenate([f(im2,0)*ins,ins],-1).transpose(0,3,1,2).astype(np.float16)],1);rel=fine[idx]-fine[ii][:,None];shape=np.stack([(rel*T[ii][:,None]).sum(-1),(rel*N[ii][:,None]).sum(-1)],1).astype(np.float32)/30
    v=im[m>0];H=np.histogramdd(v,bins=(6,6,5),range=((-2.5,2.5),(-2.5,2.5),(-.5,2)))[0].ravel();H/=max(1,H.sum())
    return dict(strip=strip,shape=shape,pts=(fine[ii]+[x+x0,y+y0]).astype(np.float32),nrm=N[ii].astype(np.float32),hist=H.astype(np.float32),area=int(m.sum()),box=(x+x0,y+y0,w,h),tick=0.,lines=L)
def loadg(p):
    import trimesh
    m=trimesh.load(p,force='mesh',process=False);v=np.asarray(m.vertices,float);f=np.asarray(m.faces)
    try:
        t=m.visual.material;I=t.baseColorTexture if hasattr(t,'baseColorTexture') else t.image;I=np.asarray(I.convert('RGB'));uv=np.asarray(m.visual.uv)
    except Exception:I=uv=None
    return v,f,I,uv
def facemap(p,W=1600,flip=0):
    v,f,I,uv=loadg(p);a,b,c=v[f[:,0]],v[f[:,1]],v[f[:,2]];n=np.cross(b-a,c-a);A=np.linalg.norm(n,axis=1)/2;n=n/(2*A[:,None]+1e-15)
    # front = direction with most near-coplanar area
    best=None;rng=np.random.default_rng(0)
    for d in n[rng.choice(len(n),400,p=A/A.sum())]:
        s=(A*np.clip((n@d-.85)/.15,0,1)).sum()
        if best is None or s>best[0]:best=(s,d)
    d=best[1]
    for _ in range(5):q=(A[:,None]*n*((n@d)>.8)[:,None]).sum(0);d=q/np.linalg.norm(q)
    if flip:
        q=(A[:,None]*n*((n@d)<-.8)[:,None]).sum(0);d=q/np.linalg.norm(q)
    up=np.array([0,1.,0]);up=up if abs(d@up)<.9 else np.array([0,0,-1.]);x=np.cross(up,d);x/=np.linalg.norm(x);y=np.cross(d,x);P=np.c_[v@x,-(v@y),v@d];lo=P.min(0);s=W/max(np.ptp(P[:,0]),np.ptp(P[:,1]));P=(P-lo)*s
    H,Wd=int(P[:,1].max())+2,int(P[:,0].max())+2;Z=np.full((H,Wd),-1e9,np.float32);C=np.zeros((H,Wd,3),np.float32)
    # splat dense samples of front-facing triangles, keep the top one
    P=P.astype(np.float32);A=A.astype(np.float32);ff=np.flatnonzero(n@d>.05);ar=A[ff]*s*s;k=np.maximum(1,np.ceil(ar*2.5)).astype(int);g=np.random.default_rng(1);cs=np.cumsum(k);del n,v
    if I is not None:h,wd=I.shape[:2]
    for lo_ in range(0,int(cs[-1]),1500000):
        i0,i1=np.searchsorted(cs,[lo_,lo_+1500000]);i1=min(i1+(lo_+1500000>=cs[-1]),len(ff))
        r=np.repeat(ff[i0:i1],k[i0:i1])
        if not len(r):continue
        u=g.random((len(r),2),np.float32);u=np.where(u.sum(1,keepdims=True)>1,1-u,u);w=np.c_[1-u.sum(1),u];Q=(P[f[r]]*w[...,None]).sum(1);xi,yi=Q[:,0].astype(int),Q[:,1].astype(int);o=np.argsort(Q[:,2]);xi,yi,q=xi[o],yi[o],Q[o,2];o2=q>=Z[yi,xi];xi,yi,q,o=xi[o2],yi[o2],q[o2],o[o2];Z[yi,xi]=q
        if I is not None:
            t=(uv[f[r[o]]]*w[o][...,None]).sum(1);C[yi,xi]=I[((1-t[:,1])*(h-1)).astype(int)%h,(t[:,0]*(wd-1)).astype(int)%wd][:,::-1]
    M=Z>-1e8;M2=cv.morphologyEx(M.astype(np.uint8),cv.MORPH_CLOSE,np.ones((5,5),np.uint8));hole=((M2>0)&~M).astype(np.uint8)
    z=np.where(M,Z,0).astype(np.float32);k_=np.ones((3,3),np.float32)
    for _ in range(3):
        den=cv.filter2D(M.astype(np.float32),-1,k_);fill=(~M)&(den>0)&(M2>0);z=np.where(fill,cv.filter2D(z*M,-1,k_)/np.maximum(den,1),z);C=np.where(fill[...,None],cv.filter2D(C*M[...,None],-1,k_)/np.maximum(den,1)[...,None],C);M=M|fill
    return C.astype(np.uint8),z,M,s
def shade(z,M):
    g=cv.GaussianBlur(z,(0,0),1.2);gx=cv.Sobel(g,cv.CV_32F,1,0)/8;gy=cv.Sobel(g,cv.CV_32F,0,1)/8;n=1/np.sqrt(1+gx**2+gy**2);s=(.55*gx+.55*gy+.63)*n;return (np.clip(s,0,1)*255*M).astype(np.uint8)

def read_photo(p):
    "brightness, mask and picture. transparent background is best; otherwise the border colour is taken as background"
    a=cv.imread(p,cv.IMREAD_UNCHANGED)
    if a is None:raise ValueError(f'cannot read {p}')
    if a.dtype!=np.uint8:a=(a/max(1,a.max())*255).astype(np.uint8)
    if a.ndim==2:a=cv.cvtColor(a,cv.COLOR_GRAY2BGR)
    if a.shape[2]==4 and (a[...,3]<128).mean()>.01:m=a[...,3]>127
    else:
        c=a[...,:3].astype(np.float32);e=max(3,int(min(c.shape[:2])*.02));b=np.concatenate([c[:e].reshape(-1,3),c[-e:].reshape(-1,3),c[:,:e].reshape(-1,3),c[:,-e:].reshape(-1,3)]);k=np.median(b,0);d=np.linalg.norm(c-k,axis=2);m=d>max(14,3*np.percentile(np.linalg.norm(b-k,axis=1),80))
        m=cv.morphologyEx(cv.morphologyEx(m.astype(np.uint8),cv.MORPH_CLOSE,np.ones((9,9),np.uint8)),cv.MORPH_OPEN,np.ones((5,5),np.uint8))>0
    n,L,st,_=cv.connectedComponentsWithStats(m.astype(np.uint8));
    if n<2:raise ValueError(f'no block found in {p}')
    q=1+st[1:,4].argmax();m=(L==q).astype(np.uint8);c=cv.findContours(m,0,2)[0];m=cv.drawContours(np.zeros_like(m),c,-1,1,-1);return a[...,:3],m
def load(paths,unit=None,log=print):
    """all blocks at one common scale. photos must share a scale already, or pass unit={file name: mm per px}.
    returns [dict(name, picture, mask, z, scale, ...edge description)]"""
    raw=[]
    for p in paths:
        x=os.path.splitext(p)[1].lower();n=os.path.basename(p)
        try:
            if x in MESH:_,z,M,s=facemap(p,900);raw.append((p,n,'scan',None,None,M.sum()/s**2,s))
            else:a,m=read_photo(p);u=(unit or {}).get(n,1.);raw.append((p,n,'photo',a,m,m.sum()*u*u,1/u))
        except Exception as e:log(f'skipped {n}: {e}')
    if not raw:return []
    if len({r[2] for r in raw})>1:raise ValueError('mix of photos and scans: match them separately, the model for each is different')
    k=SIZE/np.sqrt(np.median([r[5] for r in raw]));o=[]     # px per real unit
    for p,n,kind,a,m,_,s in raw:
        if kind=='scan':
            _,z,M,s0=facemap(p,900);W=int(round(max(z.shape)*k/s0));C,z,M,s1=facemap(p,max(W,40));m=cv.morphologyEx(M.astype(np.uint8),cv.MORPH_CLOSE,np.ones((5,5),np.uint8));w=M.astype(np.float32);z=np.where(M,z,cv.GaussianBlur(np.where(M,z,0).astype(np.float32),(0,0),3)/np.maximum(cv.GaussianBlur(w,(0,0),3),1e-3)).astype(np.float32);g=1;pic=C if C.any() else np.dstack([shade(z,M)]*3);f=k/s0*s0/k
        else:
            f=k/s;sz=(max(8,int(a.shape[1]*f)),max(8,int(a.shape[0]*f)));pic=cv.resize(a,sz,interpolation=cv.INTER_AREA if f<1 else cv.INTER_CUBIC);m=cv.resize(m,sz,interpolation=cv.INTER_NEAREST);z=cv.cvtColor(pic,cv.COLOR_BGR2GRAY).astype(np.float32);z=np.clip(z/max(20,np.percentile(z[m>0],97)),0,1.15);g=20
        r=describe(z,m,gain=g)
        if r is None:log(f'skipped {n}: too small next to the others');continue
        r.update(id=n,picture=pic,mask=m,scale=f,group=0);o.append(r)
    return o
