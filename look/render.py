"blocks as small pictures: where can two blocks touch, and what does the seam look like there"
import cv2 as cv
import numba as nb
import numpy as np
U=4          # px of the working scale (1.18 px/mm) per picture cell
MINO=18      # blocks must face each other over at least this many cells (72 px, 6 cm)
@nb.njit(cache=True)
def props(ma,mb,step,mino,q,vert):
    "every contact position of b below a (vert) or to the right of a. returns rows: dx,dy,facing length,mean gap,cells of gap spread"
    if not vert:ma=ma.T;mb=mb.T
    ha,wa=ma.shape;hb,wb=mb.shape;ba=np.full(wa,-1);tb=np.full(wb,10**6)
    for x in range(wa):
        for y in range(ha-1,-1,-1):
            if ma[y,x]:ba[x]=y;break
    for x in range(wb):
        for y in range(hb):
            if mb[y,x]:tb[x]=y;break
    o=[]
    for s in range(-wb+mino,wa-mino+1,step):
        d=[]
        for x in range(wb):
            X=x+s
            if 0<=X<wa and ba[X]>=0 and tb[x]<10**6:d.append(ba[X]+1-tb[x])
        if len(d)<mino:continue
        v=np.sort(np.array(d));dy=v[min(len(v)-1,int(q*len(v)))];g=dy-v;o.append((float(s),float(dy),float(len(v)),g.mean(),g.std()))
    r=np.array(o) if len(o) else np.zeros((0,5));
    if not vert and len(r):t=r[:,0].copy();r[:,0]=r[:,1];r[:,1]=t
    return r
@nb.njit(cache=True)
def render(ia,ma,ib,mb,dx,dy,vert,S,f,out):
    "picture of both blocks around the middle of the seam. f: cells per output pixel"
    ha,wa=ma.shape;hb,wb=mb.shape
    if vert:cx=(max(0,dx)+min(wa,dx+wb))/2;cy=dy+0.
    else:cy=(max(0,dy)+min(ha,dy+hb))/2;cx=dx+0.
    x0=int(cx-S*f/2);y0=int(cy-S*f/2)
    for Y in range(S):
        for X in range(S):
            a=b=c=0.
            for j in range(f):
                for i in range(f):
                    y=y0+Y*f+j;x=x0+X*f+i
                    if 0<=y<ha and 0<=x<wa and ma[y,x]:a+=ia[y,x];b+=1
                    y-=dy;x-=dx
                    if 0<=y<hb and 0<=x<wb and mb[y,x]:
                        if not(0<=y+dy<ha and 0<=x+dx<wa and ma[y+dy,x+dx]):a+=ib[y,x]
                        c+=1
            k=f*f;out[0,Y,X]=a/k/255;out[1,Y,X]=b/k;out[2,Y,X]=c/k
def small(z,m):
    "working scale picture (0-1, 1=white) and mask to cells"
    h,w=m.shape;H,W=(h+U-1)//U*U,(w+U-1)//U*U;i=np.pad((1-z)*m*255,((0,H-h),(0,W-w)));m=np.pad(m.astype(np.float32),((0,H-h),(0,W-w)));return cv.resize(i.astype(np.float32),(W//U,H//U),interpolation=cv.INTER_AREA).clip(0,255).astype(np.uint8),(cv.resize(m,(W//U,H//U),interpolation=cv.INTER_AREA)>.5).astype(np.uint8)
