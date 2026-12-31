"straight painted lines on every piece: position, direction, length, and the colour step across them"
import sys
import cv2 as cv,numpy as np,pickle,glob,os
from prep import clean
def lines(p):
    a=cv.imread(p,-1);m=(a[:,:,3]>120).astype(np.uint8);x,y,w,h=cv.boundingRect(m);a=a[y:y+h,x:x+w];m=m[y:y+h,x:x+w];b,_=clean(a[:,:,:3].copy(),m)
    lab=cv.cvtColor(b.astype(np.float32)/255,cv.COLOR_BGR2LAB);k=cv.erode(cv.copyMakeBorder(m,1,1,1,1,cv.BORDER_CONSTANT,value=0),np.ones((3,3),np.uint8),iterations=6)[1:-1,1:-1]
    # keep background out of the gradients: fill it with nearby paint
    n=cv.GaussianBlur(lab*m[...,None],(0,0),9);d=cv.GaussianBlur(m.astype(np.float32),(0,0),9);lab=np.where(m[...,None]>0,lab,n/np.maximum(d,1e-3)[...,None])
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
            if ln>=60 and dens>.42 and rms<1.9:
                tt=np.linspace(.04,.96,25)[:,None]*(p1-p0)+p0;sm=lambda d:lab[(tt+nn*d)[:,1].astype(int).clip(0,H-1),(tt+nn*d)[:,0].astype(int).clip(0,W-1)]
                ds=(sm(5)+sm(7))/2-(sm(-5)+sm(-7))/2;step=np.median(ds,0);con=np.linalg.norm(step);coh=(ds@step>0).mean() if con>0 else 0
                # step sign convention: + side is (-dy,dx) of p0->p1
                if con>5 and coh>.72:
                    if v@(p1-p0)<0:step=-step
                    out.append(np.r_[p0+[x,y],p1+[x,y],ln,step])
        if not kill.any():kill=al&(V0==b_).any(1)
        if not kill.any():break
        V-=np.bincount(V0[kill].ravel(),vw[kill].ravel(),nb);al&=~kill
        if len(out)>=18:break
    return out
def one(p):
    cv.setNumThreads(1);return os.path.basename(p)[:-4],np.array(lines(p),float).reshape(-1,8)
if __name__=='__main__':
    from multiprocessing import Pool
    P=glob.glob('solved/**/RPf_*.png',recursive=True)+glob.glob('open/**/RPf_*.png',recursive=True)
    with Pool(4) as q:D=dict(q.imap_unordered(one,P,8))
    pickle.dump(D,open('prep/lines.pkl','wb'));print(len(D),'pieces; with lines',sum(len(v)>0 for v in D.values()),'mean',np.mean([len(v) for v in D.values()]))
