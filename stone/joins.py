"score placements, let blocks vouch for each other, build clusters"
import collections
import heapq
import math
import cv2 as cv
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier as HG
def rel(X):
    if not len(X):return X
    z=[X];
    for c in(3,7,24,26,8,20,28):z.append((X[:,c]-np.sort(X[:,c])[::-1][:3].mean())[:,None])
    return np.hstack(z)
def fitm(d,cols=None,seeds=2):
    d=[x for x in d if len(x[3])];X=np.vstack([rel(x[3]) if cols is None else x[3][:,cols] for x in d]);y=np.concatenate([x[4] for x in d]);w=np.concatenate([np.full(len(x[3]),1/len(x[3])**.5) for x in d]);return [HG(max_iter=250,learning_rate=.05,max_leaf_nodes=12,min_samples_leaf=40,l2_regularization=5,random_state=s,max_features=.4).fit(X,y,w) for s in range(seeds)]
def pr(M,X,cols=None):return np.mean([m.predict_proba(rel(X) if cols is None else X[:,cols])[:,1] for m in M],0) if len(X) else np.zeros(0)
inv=lambda r,T:(r.conjugate(),-T*r.conjugate())
mul=lambda a,b:(a[0]*b[0],a[0]*b[1]+a[1])      # a then b: x -> a(b(x))
def near(a,b,d=40,deg=8):return abs(a[1]-b[1])<d and (a[0]*b[0].conjugate()).real>math.cos(math.radians(deg))
def feats(o,d=40):
    "o rows: i,j,p,r,T,X,S,rij,rji,(label)"
    o=[(*x[:3],complex(x[3]),complex(x[4]),*x[5:]) for x in o];E=collections.defaultdict(list)
    for n,x in enumerate(o):E[x[0],x[1]].append((x[2],x[3],x[4],n))
    # merged two-way table: pose of j in i, with strength
    U=collections.defaultdict(list)
    for (i,j),v in E.items():
        for p,r,T,n in v:U[i,j].append((p,r,T));U[j,i].append((p,*inv(r,T)))
    V={q:[t for t in v if t[0]>=.08] for q,v in U.items()}
    nb=collections.defaultdict(set)
    for i,j in U:nb[i].add(j)
    best={i:sorted((max(p for p,_,_ in U[i,j]) for j in nb[i]),reverse=True) for i in nb};F=[]
    for n,x in enumerate(o):
        i,j,p,r,T=x[:5];rec=max([q for q,r2,T2,_ in E.get((j,i),[]) if near((r,T),inv(r2,T2),d)],default=0);oth=max([q for q,r2,T2 in U[i,j] if not near((r,T),(r2,T2),d)],default=0);tri=[]
        for k in nb[i]&nb[j]:
            b=0
            for p1,r1,T1 in V[i,k]:
                for p2,r2,T2 in V[k,j]:
                    if p1*p2>b and near((r,T),mul((r1,T1),(r2,T2)),d*1.4,10):b=p1*p2
            if b:tri.append(b)
        tri.sort(reverse=True);m=max(p,rec);bi,bj=best[i],best[j];F.append(np.r_[x[5],x[6:9],p,rec,p*rec,oth,p-oth,sum(tri),tri[0] if tri else 0,tri[1] if len(tri)>1 else 0,len(tri),sum(q>m+1e-9 for q in bi),sum(q>m+1e-9 for q in bj),m-bi[0],m-bj[0],m-(bi[1] if len(bi)>1 else 0),m-(bj[1] if len(bj)>1 else 0)])
    return np.array(F,np.float32)
def fit2(XY,seeds=3):
    X=np.vstack([x for x,_ in XY]);y=np.concatenate([y for _,y in XY]);return [HG(max_iter=200,learning_rate=.05,max_leaf_nodes=10,min_samples_leaf=40,l2_regularization=8,random_state=s,max_features=.4).fit(X,y) for s in range(seeds)]
def p2(M,X):return np.mean([m.predict_proba(X)[:,1] for m in M],0)
def average_precision(y,p):o=np.argsort(-p);y=y[o];return (np.cumsum(y)/np.arange(1,len(y)+1))[y>0].mean()
C=lambda x:x@np.array([1,1j])
def overlap(polyA,polyB,q=5):
    "how deep the pieces of B sink into the pieces of A (px)"
    a=np.concatenate(polyA);b=np.concatenate(polyB);lo=complex(max(a.real.min(),b.real.min()),max(a.imag.min(),b.imag.min()));hi=complex(min(a.real.max(),b.real.max()),min(a.imag.max(),b.imag.max()));w,h=int((hi.real-lo.real)/q)+3,int((hi.imag-lo.imag)/q)+3
    if hi.real<=lo.real or hi.imag<=lo.imag:return 0.
    def draw(P):
        m=np.zeros((h,w),np.uint8)
        for z in P:u=(z-lo)/q+1+1j;cv.fillPoly(m,[np.c_[u.real,u.imag].round().astype(np.int32)],1)
        return m
    m=draw(polyA)&draw(polyB);return float(cv.distanceTransform(cv.copyMakeBorder(m,1,1,1,1,cv.BORDER_CONSTANT,value=0),cv.DIST_L2,3).max()*2*q)
def edges(o,q,lo=.05):
    "one entry per distinct placement of a pair"
    U=collections.defaultdict(list)
    for x,p in sorted(zip(o,q),key=lambda t:-t[1]):
        if p<lo:break
        i,j,r,T=x[0],x[1],complex(x[3]),complex(x[4])
        if i>j:i,j=j,i;r,T=inv(r,T)
        if not any(near((r,T),e[1:]) for e in U[i,j]):U[i,j].append((float(p),r,T))
    return U
def build(U,poly,thr=.8,maxpen=24,d=55,maxn=999,seed=.5):
    n=len(poly);cl={i:{i:(1+0j,0j)} for i in range(n)};of=list(range(n));H=[]
    ev=collections.defaultdict(list)          # cluster pair -> hypotheses
    def world(c):return [poly[m]*p[0]+p[1] for m,p in cl[c].items()]
    def propose(a,b):
        "best supported placement of cluster b in cluster a"
        h=[]
        for m,pm in cl[a].items():
            for k in adjn[m]:
                if of[k]!=b:continue
                es=U[m,k] if m<k else [(p,*inv(r,T)) for p,r,T in U[k,m]]
                for p,r,T in es:h.append((p,m,k,mul(mul(pm,(r,T)),inv(*cl[b][k]))))
        best=None;c0=np.mean([poly[m].mean()*p[0]+p[1] for m,p in cl[b].items()])
        for p,m,k,P in h:
            if p<.25:continue
            v=collections.defaultdict(float)
            for p_,m_,k_,P_ in h:
                if abs((P[0]*c0+P[1])-(P_[0]*c0+P_[1]))<d and (P[0]*P_[0].conjugate()).real>.985:v[m_,k_]=max(v[m_,k_],p_)
            s=1-np.prod([1-min(x,.97) for x in sorted(v.values(),reverse=True)[:6]])
            # votes from blocks that say something else
            t=max([p_ for p_,m_,k_,P_ in h if (m_,k_) not in v],default=0);s=s*(1-.5*t)
            if p>=seed and (best is None or s>best[0]):best=(s,P,len(v))
        return best
    adjn=collections.defaultdict(set)
    for i,j in U:adjn[i].add(j);adjn[j].add(i)
    ver=collections.Counter()
    def push(a,b):
        x=propose(a,b)
        if x and x[0]>=thr:heapq.heappush(H,(-x[0],a,b,ver[a],ver[b],x[1],x[2]))
    for i,j in U:push(i,j)
    log=[]
    while H:
        s,a,b,va,vb,P,nv=heapq.heappop(H)
        if a not in cl or b not in cl or ver[a]!=va or ver[b]!=vb or len(cl[a])+len(cl[b])>maxn:continue
        new={m:mul(P,p) for m,p in cl[b].items()}
        if overlap(world(a),[poly[m]*p[0]+p[1] for m,p in new.items()])>maxpen:continue
        cl[a].update(new);del cl[b];ver[a]+=1;log.append((-s,len(cl[a]),nv))
        for m in new:of[m]=a
        for c in {of[k] for m in cl[a] for k in adjn[m]}-{a}:push(a,c)
    return cl,log
