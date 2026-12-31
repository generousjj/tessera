import sys
from mesh3 import *
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Ro
import pickle
BASE=pickle.load(open('base.pkl','rb')) if os.path.exists('base.pkl') else {}
def world(i,r=1+0j,T=0j):
    c,n,a,M=load(i)
    if i in BASE:rb,tb=BASE[i];r,T=r*rb,r*tb+T
    z=(c[:,0]*6+M[3])+1j*(c[:,2]*6+M[4]);z=(z*r+T)/6;m=(n[:,0]+1j*n[:,2])*r
    return np.c_[z.real,c[:,1],z.imag].astype(float),np.c_[m.real,n[:,1],m.imag].astype(float),a.astype(float)
def plane(c,n,a,mid,rad=30):
    f=(n[:,1]>.93)&(np.hypot(c[:,0]-mid[0],c[:,2]-mid[2])<rad)
    if f.sum()<200:f=(n[:,1]>.93)
    p=c[f];
    for _ in range(3):
        q=np.c_[p[:,0],p[:,2],np.ones(len(p))];w=np.linalg.lstsq(q,p[:,1],rcond=None)[0];e=abs(p[:,1]-q@w);p=p[e<np.percentile(e,80)+.05]
    N=np.array([-w[0],1,-w[1]]);return N/np.linalg.norm(N),np.array([mid[0],w[0]*mid[0]+w[1]*mid[2]+w[2],mid[2]])
class Pair:
    def __init__(s,A,B,r,T,rng=None,seedpts=9000):
        s.A=world(A);s.B=world(B,r,T);f=lambda X:(abs(X[1][:,1])<.8)
        a=[x[f(s.A)] for x in s.A];b=[x[f(s.B)] for x in s.B]
        d=cKDTree(b[0][:,[0,2]]).query(a[0][:,[0,2]],distance_upper_bound=12)[0];a=[x[d<30] for x in a] if 0 else a
        near=np.isfinite(d);s.mid=a[0][near].mean(0) if near.any() else a[0].mean(0);t=a[0][near][:,[0,2]]-s.mid[[0,2]];u=np.linalg.svd(t,full_matrices=False)[2][0];s.u=np.array([u[0],0,u[1]])
        g=np.random.default_rng(0);s.a=[x[near] for x in a];k=min(seedpts,len(s.a[0]));q=g.permutation(len(s.a[0]))[:k];s.a=[x[q] for x in s.a];s.ascale=near.sum()/k
        far=np.hypot(b[0][:,0]-s.mid[0],b[0][:,2]-s.mid[2])<np.ptp(t@u)+60;s.b=[x[far] for x in b];w=g.permutation(len(s.b[0]))[:60000];s.b=[x[w] for x in s.b]
        # make the painted faces flush
        Na,Pa=plane(*s.A,s.mid);Nb,Pb=plane(*s.B,s.mid);v=np.cross(Nb,Na);s.R0=Ro.from_rotvec(v/ (np.linalg.norm(v)+1e-12)*np.arcsin(min(1,np.linalg.norm(v)))).as_matrix();s.t0=Pa-s.R0@Pb;s.Na,s.Pa,s.Nb,s.Pb=Na,Pa,Nb,Pb
    def trim(s,k):
        if k is None:s.a,s.ascale=s.full
        else:s.full=(s.a,s.ascale);m=len(s.a[0]);k=min(k,m);s.a=[x[:k] for x in s.a];s.ascale=s.ascale*m/k
    def run(s,slide=0.,back=0.):
        # move A side points into B frame each iteration (B tree fixed)
        tr=getattr(s,'tr',None) or cKDTree(s.b[0]);s.tr=tr;R=s.R0.copy();t=s.t0+s.u*slide;P,N,ar=s.a;c0=s.mid
        for it,dm in enumerate([7]*8+[4]*8+[2.5]*8+[1.5]*8):
            Pi=(P-t)@R;Ni=N@R;d,j=tr.query(Pi,distance_upper_bound=dm);ok=np.isfinite(d);j2=np.where(ok,j,0);ok&=(Ni*s.b[1][j2]).sum(1)<-.35
            if ok.sum()<60:break
            q=s.b[0][j2[ok]]@R.T+t;nb=s.b[1][j2[ok]]@R.T;p=P[ok];e=((q-p)*nb).sum(1)   # move B by (w,x): want ((q+w x (q-c)+x)-p).n=0
            J=np.c_[np.cross(q-c0,nb),nb];w=1/(1+(e/ (dm/3))**2);H=(J*w[:,None]).T@J;H+=np.diag([400]*3+[1.0]*3)*len(e)/400;x=-np.linalg.solve(H,(J*w[:,None]).T@e)
            dR=Ro.from_rotvec(x[:3]).as_matrix();t=dR@(t-c0)+c0+x[3:];R=dR@R
        Pi=(P-t)@R;Ni=N@R;d,j=tr.query(Pi,distance_upper_bound=3);ok=np.isfinite(d);j2=np.where(ok,j,0);dot=(Ni*s.b[1][j2]).sum(1);e=((s.b[0][j2]-Pi)*s.b[1][j2]).sum(1)
        good=ok&(dot<-.75)&(abs(e)<.4);face=ok&(dot<-.2);area=(good*s.a[2]).sum()*s.ascale
        nb=R@s.Nb;step=((R@s.Pb+t-s.Pa)*s.Na).sum();tilt=np.degrees(np.arccos(np.clip(nb@s.Na,-1,1)));mv=(R@(R.T@(s.mid-t))+t)
        sh=t+R@(s.R0.T@(c0-s.t0))-c0
        return dict(area=area,frac=good.sum()/max(1,len(P)),of=good.sum()/max(1,face.sum()),step=step,tilt=tilt,move=float(np.linalg.norm(sh-s.u*slide)),along=float((sh*s.u).sum()),R=R,t=t)
SL=[-30,-26,-22,-18,-14,-10,-6,6,10,14,18,22,26,30]
def dist(p,x,y):
    "how far apart two solutions put B, at the seam"
    P=p.a[0][:400];f=lambda q:(P-q['t'])@q['R'];return float(np.sqrt(((f(x)-f(y))**2).sum(1).mean()))
def test(A,B,r,T):
    p=Pair(A,B,r,T);p.trim(2500);C=[p.run(x) for x in(-3,0,3)];b=max(C,key=lambda q:q['area'])
    if b['of']<.4 or b['tilt']>25 or b['area']<90:return b,[(b['area'],9.)],p      # clearly no fit: skip the slides
    p.trim(None);C=[p.run(x) for x in(-3,-1.5,0,1.5,3)];b=max(C,key=lambda q:q['area']);S=[p.run(x) for x in SL];o=[(q['area'],dist(p,b,q)) for q in S]
    return b,o,p
def summ(b,o):
    back=[x for x in o if x[1]<2];away=[x[0] for x in o if x[1]>=4];return dict(area=b['area'],of=b['of'],step=b['step'],tilt=b['tilt'],move=b['move'],back=len(back),alt=max(away) if away else 0.,ratio=b['area']/max(60,max(away) if away else 60),n=len(o))
if __name__=='__main__':
    import json,multiprocessing as mp
    L=[c for c in json.load(open('cal3.json')) if all(os.path.exists(f'r3/{x}.obj') for x in c[:2])]
    def job(q):
        q,mode=q;a,b,k,g=L[q];g_=np.random.default_rng(q);z,o=im(b);c=o+z.shape[1]/2+1j*z.shape[0]/2
        try:
            if mode=='true':
                r=np.exp(1j*np.radians(g_.uniform(-3,3)));T=c-r*c+6*g_.uniform(-1.5,1.5)+6j*g_.uniform(-1.5,1.5);x,o_,p=test(a,b,r,T)
                P=p.a[0][:400];truth=np.eye(3);rr=np.array([[r.real,0,-r.imag],[0,1,0],[r.imag,0,r.real]]);tt=np.array([T.real/6,0,T.imag/6])
                Pb=(P-x['t'])@x['R'];orig=(Pb-tt)@rr;ma,mb=load(a)[3],load(b)[3];orig=orig-[(mb[3])/6,0,(mb[4])/6]+[(ma[3])/6,0,(ma[4])/6];err=float(np.sqrt(((orig-P)**2).sum(1).mean()))
                return q,mode,summ(x,o_),err
            # wrong partner: another painting's piece put where b was, its own broken side facing the seam
            w=L[(q+5)%len(L)][1];zw,ow=im(w);r=np.exp(1j*g_.uniform(0,6.28));best=None
            A=world(a);Bt=world(b);d=cKDTree(Bt[0][::5][:,[0,2]]).query(A[0][::5][:,[0,2]])[0];mid=A[0][::5][d<3][:,[0,2]].mean(0) if (d<3).any() else A[0].mean(0)[[0,2]];cb=Bt[0].mean(0)[[0,2]];dr=(cb-mid)/np.linalg.norm(cb-mid)
            W=world(w,r,0j);xz=W[0][:,[0,2]];lo=xz@dr;e=xz[np.argsort(lo)[:200]].mean(0);T=6*complex(*(mid-e));x,o_,p=test(a,w,r,T);return q,mode,summ(x,o_),0
        except Exception as e:return q,mode,None,repr(e)
    with mp.get_context('fork').Pool(4) as P:R=P.map(job,[(q,m) for q in range(len(L)) for m in('true','wrong')],chunksize=1)
    import pickle;pickle.dump(R,open('out/cal3res.pkl','wb'))
    for m in('true','wrong'):
        print(m)
        for q,mo,x,e in R:
            if mo==m:print(L[q][0][-3:],L[q][1][-3:],{k:round(v,2) for k,v in x.items()} if x else '', 'err mm',e if isinstance(e,str) else round(e,2))
