import sys
import numpy as np,os,cv2 as cv
from rend import PATH,im
def load(i):
    p=f'r3/{i}.npz'
    if os.path.exists(p):
        z=np.load(p);return z['v'],z['n'],z['a'],z['M']
    v=[];t=[]
    for l in open(f'r3/{i}.obj'):
        if l[:2]=='v ':v.append(l[2:])
        elif l[:2]=='f ':t.append(' '.join(x.split('/')[0] for x in l.split()[1:4]))
    v=np.array(' '.join(v).split(),float).reshape(-1,3);t=np.array(' '.join(t).split(),int).reshape(-1,3)-1
    A,B,C=v[t[:,0]],v[t[:,1]],v[t[:,2]];n=np.cross(B-A,C-A);a=np.linalg.norm(n,axis=1)/2;c=(A+B+C)/3;n/=2*a[:,None]+1e-12
    # face samples; register silhouette (x, +-z) to the 6px/mm image mask -> M: sign of z and offset
    m,o=im(i);m=(m[:,:,3]>120).astype(np.uint8);best=None
    for sx in(1,-1):
      for sg in(1,-1):
        q=np.c_[v[:,0]*sx,v[:,2]*sg]*6;lo=q.min(0);w=(np.ptp(q,0)).astype(int)+2;s=np.zeros(w[::-1],np.uint8)
        tri=((q-lo)[t]).round().astype(np.int32)
        for k in range(0,len(tri),1):pass
        s[(q[:,1]-lo[1]).astype(int),(q[:,0]-lo[0]).astype(int)]=1;s=cv.morphologyEx(s,cv.MORPH_CLOSE,np.ones((13,13),np.uint8))
        P=60;a1=cv.resize(cv.copyMakeBorder(s,P,P,P,P,0),None,fx=.25,fy=.25,interpolation=cv.INTER_AREA).astype(np.float32);b1=cv.resize(m,None,fx=.25,fy=.25,interpolation=cv.INTER_AREA).astype(np.float32)
        H=max(a1.shape[0],b1.shape[0]+2);W=max(a1.shape[1],b1.shape[1]+2);a2=np.zeros((H,W),np.float32);a2[:a1.shape[0],:a1.shape[1]]=a1
        R=cv.matchTemplate(a2,b1,cv.TM_CCORR);_,mx,_,(x,y)=cv.minMaxLoc(R);iou=mx/(a2.sum()+b1.sum()-mx)
        # image px = q - lo + P - 4*(x,y) + o
        off=-lo+P-4*np.array([x,y])+np.array([o.real,o.imag])
        if best is None or iou>best[0]:best=(iou,sx,sg,off[0],off[1])
    np.savez(p,v=c.astype(np.float32),n=n.astype(np.float32),a=a.astype(np.float32),M=np.array(best));return c,n,a,np.array(best)
if __name__=='__main__':
    for i in sys.argv[1:]:
        c,n,a,M=load(i);print(i,'IoU %.3f sx %d sz %d off %.0f %.0f'%tuple(M),'y',c[:,1].min().round(1),c[:,1].max().round(1),'area up/down/side',a[n[:,1]>.8].sum().round(),a[n[:,1]<-.8].sum().round(),a[abs(n[:,1])<.6].sum().round())
        for s in(1,-1):
            f=n[:,1]*s>.9;q=np.c_[c[f][:,[0,2]],np.ones(f.sum())];h=c[f][:,1];w=np.linalg.lstsq(q,h,rcond=None)[0];print('   side',s,'plane rms %.2f'%np.sqrt(np.mean((h-q@w)**2)))
