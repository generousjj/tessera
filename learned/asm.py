"fit one loose piece against a whole partial reconstruction (all its pieces at once)"
import sys,re;sys.path.insert(0,'src')
from pose import *
import cv2 as cv
from scipy.ndimage import distance_transform_edt as edt
C=lambda x:x@[1,1j]
LN=pickle.load(open('prep/lines.pkl','rb'))
def ends(i):
    "each painted line as two outgoing ends: tip, outward direction, colour step seen looking outward, length"
    L=LN[i]
    if not len(L):return [np.zeros(0,complex)]*2+[np.zeros((0,3)),np.zeros(0)]
    p0,p1=L[:,0]+1j*L[:,1],L[:,2]+1j*L[:,3];u=(p1-p0)/abs(p1-p0);return [np.r_[p1,p0],np.r_[u,-u],np.r_[L[:,5:8],-L[:,5:8]],np.r_[L[:,4],L[:,4]]]
def pairlines(a,b,r=1+0j,T=0j):
    "every line end of a against every line end of b at a placement: bend (deg), sideways jump, distance, colour agreement"
    p,u,s,la=a;q,v,t,lb=b;q=q*r+T;v=v*r;an=np.degrees(np.angle(-v[None]*np.conj(u)[:,None]));w=(q[None]-p[:,None])*np.conj(u)[:,None];g=w.real/2
    off=((q[None]+v[None]*g-p[:,None]-u[:,None]*g)*np.conj(u)[:,None]).imag;cs=-(s@t.T)/(np.linalg.norm(s,axis=1)[:,None]*np.linalg.norm(t,axis=1)[None]+1e-6);return an,off,w.real,cs,np.minimum(la[:,None],lb[None])
def linefeat(A,b,poly,r,T):
    "lines that carry on, lines that bend, and lines that run into the other piece and stop"
    an,off,ga,cs,ln=pairlines(A.ends,b,r,T) if len(A.ends[0]) and len(b[0]) else [np.zeros((len(A.ends[0]),len(b[0])))]*5
    near=(ga>-20)&(ga<130)&(cs>.55);ok=near&(abs(an)<4)&(abs(off)<8);bad=near&~ok&(abs(an)<32)&(abs(off)<55)
    oa,ob=ok.any(1),ok.any(0);nok=min(oa.sum(),ob.sum());lok=(ln*ok).max(1).sum() if ok.any() else 0
    q,v=b[0]*r+T,b[1]*r;hb=np.zeros(len(q),bool);ha=np.zeros(len(A.ends[0]),bool)
    for d in(35,55,75):
        if len(q):hb|=A.depth(q+v*d)>4
        if len(ha):
            z=(A.ends[0]+A.ends[1]*d-T)*np.conj(r);ha|=np.array([cv.pointPolygonTest(poly,(float(c.real),float(c.imag)),False)>0 for c in z])
    ca,cb=ha&~oa,hb&~ob
    return [nok,lok,(cs*ok).sum()/max(1,ok.sum()),(ca*A.ends[3]).sum(),(cb*b[3]).sum(),ca.sum()+cb.sum(),(ln*bad*~oa[:,None]*~ob[None]).max() if bad.any() else 0,abs(an[ok]).mean() if nok else 9,abs(off[ok]).mean() if nok else 20,len(q)>0 and len(ha)>0]
Q=4   # px per raster cell for the overlap test
class Asm:
    def __init__(s,ms,fr,E,hb,st=2):
        s.ms=ms;P=[C(fr[m]['pts'][::st]) for m in ms];N=[C(fr[m]['nrm'][::st]) for m in ms];s.P,s.N=P,N
        s.p=np.concatenate(P);s.n=np.concatenate(N);s.U=torch.cat([E[m][0] for m in ms]);s.h=torch.cat([hb[m][0] for m in ms]);s.off=np.r_[0,np.cumsum([len(x) for x in P])]
        own=np.repeat(np.arange(len(ms)),[len(x) for x in P]);tr=cKDTree(np.c_[s.p.real,s.p.imag]);s.free=np.ones(len(s.p),bool)
        nb=tr.query_ball_point(np.c_[s.p.real,s.p.imag],35)
        for i,q in enumerate(nb):
            q=np.array(q);q=q[own[q]!=own[i]]
            if len(q) and (s.n[q]*np.conj(s.n[i])).real.min()<-.5:s.free[i]=False
        s.col=np.concatenate([fr[m]['strip'][::st,:3,0:2,9:15].astype(np.float32).mean((2,3)) for m in ms])
        s.o=np.array([s.p.real.min(),s.p.imag.min()])-400;w=((np.array([s.p.real.max(),s.p.imag.max()])+400-s.o)/Q).astype(int)+1
        M=np.zeros(w[::-1],np.uint8)
        for z in P:cv.fillPoly(M,[((np.c_[z.real,z.imag]-s.o)/Q).round().astype(np.int32)],1)
        X=[ends(fr[m]['id']) for m in ms];s.ends=[np.concatenate([x[c] for x in X]) for c in range(4)];fp=s.p[s.free];near=np.array([len(fp)>0 and abs(fp-e).min()<60 for e in s.ends[0]],bool);s.ends=[x[near] for x in s.ends]
        s.dt=(edt(M)*Q).astype(np.float32);s.M=M;H=sum(fr[m]['hist']*fr[m]['area'] for m in ms);s.hist=H/H.sum()
    def depth(s,z):
        x=((z.real-s.o[0])/Q).round().astype(int);y=((z.imag-s.o[1])/Q).round().astype(int);h,w=s.dt.shape;ok=(x>=0)&(y>=0)&(x<w)&(y<h)
        return np.where(ok,s.dt[y.clip(0,h-1),x.clip(0,w-1)],0)
def fillpts(z,step=12):
    "interior sample of a piece"
    lo=z.real.min()+1j*z.imag.min();c=np.c_[(z-lo).real,(z-lo).imag];w=(c.max(0)/step).astype(int)+2;m=np.zeros(w[::-1],np.uint8);cv.fillPoly(m,[(c/step).round().astype(np.int32)],1);y,x=np.nonzero(m);return lo+(x+1j*y)*step
def lineup(A,b,i,j,pen_,g0):
    "turn and shift b so its line j continues line i, then close the gap along the line until the pieces touch"
    p,u=A.ends[0][i],A.ends[1][i];q,v=b[0][j],b[1][j];r=-u*np.conj(v);r/=abs(r);last=None
    for g in ((10,18,26,34,42,52,64,80,100,125) if g0 is None else np.arange(max(0,g0-24),g0+60,8)):
        T=p+u*g-q*r;e=pen_(r,T)
        if e<9:return [(r,T,e)]
    return []
FN='nf fracB rw rwsum rwhi dis dismax dissum v rank k isD g pen gap gapsd rms df con cor corcon members sv0 sv1 bycontact hist frun lnok lnlen lncol lnca lncb lnstop lnbent lnan lnoff lnhas src'.split()
@torch.no_grad()
def fitasm(A,E,hb,fr,j,st=2,tp=8):
    B=fr[j];pb=C(B['pts'][::st])[::-1];nb=C(B['nrm'][::st])[::-1];cb=B['strip'][::st,:3,0:2,9:15].astype(np.float32).mean((2,3))[::-1];m=len(pb);ib_=fillpts(pb)
    R=A.U@E[j][1].T;D=R-(A.h[:,None]+hb[j][1][None])/2;Rn,Dn=R.numpy(),D.numpy();free=torch.from_numpy(A.free);hs=float(np.sqrt(A.hist*B['hist']).sum())
    H=[]
    for q in range(len(A.ms)):
        a,b=A.off[q],A.off[q+1];n=b-a;fr_=free[a:b]
        if fr_.sum()<5:continue
        for isD,X in((0,R[a:b]),(1,D[a:b])):
            X=torch.where(fr_[:,None],X,torch.tensor(-.5));S=X[torch.arange(n)[:,None],(torch.arange(n)[:,None]+torch.arange(m))%m]
            for k in(6,10,16):
                k=min(k,n,m);c=torch.cat([torch.zeros(1,m),torch.cat([S,S[:k]],0).cumsum(0)],0);V=((c[k:k+n]-c[:n])/k).numpy().copy()
                for r_ in range(tp):
                    s,t=divmod(int(V.argmax()),m);H.append((float(V[s,t]),r_,k,isD,a,n,s,t));V[np.ix_(np.arange(s-4,s+5)%n,np.arange(t-4,t+5)%m)]=-9
    H.sort(key=lambda h:-h[0]);H=[h for x in(6,10,16) for d in(0,1) for h in [h for h in H if h[2]==x and h[3]==d][:26]]
    tr=cKDTree(np.c_[A.p.real,A.p.imag]);rows=[];poses=[]
    be=ends(B['id']);poly=np.c_[C(B['pts']).real,C(B['pts']).imag].astype(np.float32);Hy=[]
    pen_=lambda r,T:max(A.depth(pb*r+T).max(),A.depth(ib_*r+T).max())
    for rk,(v,r_,k,isD,a,n,s,t) in enumerate(H):
        q=np.arange(s,s+k);ia=a+q%n;ib=(s+t+np.arange(k))%m;w=-A.n[ia].mean();w/=abs(w)+1e-9;r,sh=fit(A.p[ia],pb[ib]);rms=np.sqrt(np.mean(abs(pb[ib]*r+sh-A.p[ia])**2))
        for g in range(0,61,6):
            pen=pen_(r,sh+w*g)
            if pen<9:break
        T=sh+w*g;Hy.append((r,T,pen,v,rk%26,k,isD,g,rms,0))
        if len(be[0]) and len(A.ends[0]) and pen<20:     # straighten: bring the best bent line pair into line
            an,off,ga,cs,ln=pairlines(A.ends,be,r,T);c=(ga>-25)&(ga<130)&(cs>.6)&(abs(an)<30)&(abs(off)<60);z=np.where(c,ln*cs,0)
            if c.any():
                i_,j_=divmod(int(z.argmax()),z.shape[1]);Hy+=[h+(v,rk%26,k,isD,g,rms,1) for h in lineup(A,be,i_,j_,pen_,ga[i_,j_])]
    if len(be[0]) and len(A.ends[0]):                    # placements suggested by lines alone
        cs=-(A.ends[2]@be[2].T)/(np.linalg.norm(A.ends[2],axis=1)[:,None]*np.linalg.norm(be[2],axis=1)[None]+1e-6);z=np.where(cs>.8,np.minimum(A.ends[3][:,None],be[3][None])*cs,0)
        for ix in np.argsort(-z.ravel())[:40]:
            if z.ravel()[ix]<=0:break
            i_,j_=divmod(int(ix),z.shape[1]);Hy+=[h+(0.,26,0,0,0,0.,2) for h in lineup(A,be,i_,j_,pen_,None)]
    for r,T,pen,v,rk,k,isD,g,rms,src in Hy:
        if any(abs(r-r0)<.03 and abs(T+r*pb.mean()-c0)<7 for r0,_,c0 in poses):continue
        z=pb*r+T;d,jj=tr.query(np.c_[z.real,z.imag]);f=(d<45)&((nb*r*np.conj(A.n[jj])).real<-.5);nf=f.sum()
        if nf<3 or pen>20:continue
        x,y=A.col[jj[f]],cb[f];con=(x.std(0).mean()+y.std(0).mean())/2;cor=((x-x.mean(0))*(y-y.mean(0))).sum()/(np.sqrt(((x-x.mean(0))**2).sum()*((y-y.mean(0))**2).sum())+1e-3)
        bi=np.arange(m)[f];rw,di=Rn[jj[f],bi],Dn[jj[f],bi];who=np.searchsorted(A.off,jj[f],'right');mem=sum((who==u).sum()>=4 for u in set(who));p=z[f]-z[f].mean();sv=np.linalg.svd(np.c_[p.real,p.imag],compute_uv=False)/np.sqrt(nf)
        run=mx=0
        for u in di>.15:run=run+1 if u else 0;mx=max(mx,run)
        rows.append([nf,nf/m,rw.mean(),rw.sum(),(rw>.5).sum(),di.mean(),di.max(),np.maximum(di+.3,0).sum(),v,rk,k,isD,g,pen,d[f].mean(),d[f].std(),rms,np.abs(x-y).mean(),con,cor,cor*con,mem,sv[0],sv[1],di.sum(),hs,mx,*linefeat(A,be,poly,r,T),src]);poses.append((r,T,T+r*pb.mean()))
    return np.array(rows,np.float32).reshape(-1,len(FN)),poses
def load(k,R,te=None):
    f=flat(R);net=Enc('both');net.load_state_dict(torch.load(f'out/both_{k}.pt'));E=embed(net.eval(),f);return f,E,hubs(E)
def right(p,c,size):r,T,_=p;return abs(np.degrees(np.angle(r)))<15 and abs(c*r+T-c)<max(40,.25*size)
if __name__=='__main__':
    torch.set_num_threads(1);k=int(sys.argv[1]);R=pickle.load(open('prep/solved.pkl','rb'));fo=folds(R);R=[r for r in R if fo[r[0]]==k];f,E,hb=load(k,R);rng=np.random.default_rng(k);t0=time.time()
    full=[Asm([x['k'] for x in r[1]],f,E,hb) for r in R];ad=adj(R);nb={i:0 for i in range(len(f))}
    for a,b in ad:nb[a]+=1;nb[b]+=1
    o=[]
    for gi,r in enumerate(R):
        ms=[x['k'] for x in r[1]]
        if len(ms)<2:continue
        for j in ms:
            if not nb[j]:continue
            A=Asm([m for m in ms if m!=j],f,E,hb);X,P=fitasm(A,E,hb,f,j);y=np.array([right(p,C(f[j]['pts']).mean(),f[j]['area']**.5) for p in P],bool);o.append((j,gi,1,X,y,nb[j],len(ms)-1,f[j]['area']))
            for q in rng.choice([q for q in range(len(R)) if q!=gi],2,replace=False):
                X,P=fitasm(full[q],E,hb,f,j);o.append((j,int(q),0,X,np.zeros(len(P),bool),0,len(R[q][1]),f[j]['area']))
    pickle.dump(o,open(f'out/asm_{k}.pkl','wb'));t=[x for x in o if x[2]];print(k,'pieces',len(t),'right pose proposed',round(np.mean([x[4].any() for x in t]),3),f'{time.time()-t0:.0f}s',flush=True)
