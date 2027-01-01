"do straight carved lines carry on across the gap between two blocks? no training needed. everything in pixels at about 1.18 px/mm"
import cv2 as cv
import numba as nb
import numpy as np
def damage(z,m):
    "z ink-dark image (0-255), m mask. returns mask of drawn damage"
    k=((z<128)&m).astype(np.uint8);n,l,s,_=cv.connectedComponentsWithStats(k,connectivity=8)
    big=np.maximum(s[:,2],s[:,3]);small=(big<14);small[0]=False
    d=cv.boxFilter(small[l].astype(np.float32),-1,(17,17))                       # many little marks close together
    blob=cv.morphologyEx(k,cv.MORPH_OPEN,cv.getStructuringElement(2,(7,7)))      # ink much thicker than a carved line
    thick=cv.boxFilter(k.astype(np.float32),-1,(17,17))                          # crowded ink of any kind
    r=((d>.10)|(thick>.55)).astype(np.uint8)|cv.dilate(blob,np.ones((5,5),np.uint8))
    r=cv.morphologyEx(r,cv.MORPH_CLOSE,cv.getStructuringElement(2,(11,11)))
    n,l,s,_=cv.connectedComponentsWithStats(r);r=(s[:,4]>150)[l]&(l>0)
    return r&m
def segs(z,m,d):
    "straight carved lines of one block: x0,y0,x1,y1,angle,length. z: dark-ink picture, m: block mask, d: damage to ignore"
    e=cv.createLineSegmentDetector(0);z=z.copy();z[~m]=255;z[d]=255;L=e.detect(cv.GaussianBlur(z,(3,3),0))[0]
    if L is None:return np.zeros((0,6))
    L=L.reshape(-1,4).astype(float);n=np.hypot(L[:,2]-L[:,0],L[:,3]-L[:,1]);L=L[n>28]
    e=cv.erode(np.pad(m,1).astype(np.uint8),np.ones((9,9),np.uint8))[1:-1,1:-1]>0;mx=((L[:,0]+L[:,2])/2).astype(int).clip(0,m.shape[1]-1);my=((L[:,1]+L[:,3])/2).astype(int).clip(0,m.shape[0]-1);L=L[e[my,mx]]
    o=np.argsort(-np.hypot(L[:,2]-L[:,0],L[:,3]-L[:,1]));K=[]                      # two edges of one drawn line -> one line
    for l in L[o]:
        t=np.arctan2(l[3]-l[1],l[2]-l[0]);u=np.array([np.cos(t),np.sin(t)]);dup=False
        for k in K:
            if abs(np.sin(t-k[4]))<.06:
                c=(l[:2]+l[2:])/2-k[:2];s=c@np.array([np.cos(k[4]),np.sin(k[4])]);p=abs(c[1]*np.cos(k[4])-c[0]*np.sin(k[4]))
                if p<5 and -10<s<k[5]+10:dup=True;break
        if not dup:K.append(np.array([*l,t,np.hypot(*(l[2:]-l[:2]))]))
    return np.array(K) if K else np.zeros((0,6))
@nb.njit(cache=True)
def score(A,B,mb,dx,dy,bg,gapmax,so,sa,miss):
    "lines of A that head into B: matched ones earn log-odds, clearly unmatched ones cost"
    h,w=mb.shape;S=0.;M=0
    for a in range(len(A)):
        l=A[a]
        for end in range(2):
            x,y=(l[2],l[3]) if end else (l[0],l[1]);sg=1. if end else -1.;ux=np.cos(l[4])*sg;uy=np.sin(l[4])*sg
            hit=-1.                                    # where does its continuation enter B
            for s in range(0,int(gapmax),3):
                X=int(x+ux*s-dx);Y=int(y+uy*s-dy)
                if 0<=X<w and 0<=Y<h and mb[Y,X]:hit=s;break
            if hit<0:continue
            best=0.
            for b in range(len(B)):
                k=B[b];da=np.sin(k[4]-l[4])
                if abs(da)>.14:continue
                for e2 in range(2):
                    px=(k[2] if e2 else k[0])+dx;py=(k[3] if e2 else k[1])+dy;fx=(k[0] if e2 else k[2])+dx;fy=(k[1] if e2 else k[3])+dy
                    g=(px-x)*ux+(py-y)*uy;f=(fx-x)*ux+(fy-y)*uy
                    if g<-12 or g>gapmax+45 or f<g:continue
                    p=-(px-x)*uy+(py-y)*ux;sp=so+.02*max(g,0.)+2.5*g/l[5]*.5;sq=sa+1.2/l[5]+1.2/k[5]
                    if abs(p)>3.5*sp:continue
                    ang=int(((l[4]%np.pi)/np.pi*36))%36
                    v=np.exp(-.5*(p/sp)**2-.5*(da/sq)**2)/(6.283*sp*sq)/bg[ang]
                    v=np.log(.5*v+.5) if v>0 else -.7
                    if v>best:best=v
            if best>0:S+=min(best,4.);M+=1
            elif l[5]>45:S-=miss
    return S,M
def background(L,M):
    "how common a line of each direction is along the edges of this pile, so that upright and level lines count for less"
    a=np.concatenate(L)[:,4]%np.pi;H=np.bincount((a/np.pi*36).astype(int)%36,minlength=36)+3.;return H/(np.pi/36)/(2*sum(m.shape[0]+m.shape[1] for m in M))*.5
def carry(La,Ma,Lb,Mb,dx,dy,bg,gap=90):
    "log-odds that block b belongs at dx,dy from block a, from lines alone"
    return score(La,Lb,Mb,float(dx),float(dy),bg,gap,3.,.035,.35)[0]+score(Lb,La,Ma,-float(dx),-float(dy),bg,gap,3.,.035,.35)[0]
