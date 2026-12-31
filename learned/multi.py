import sys
from place import *
import cv2 as cv,glob
from sklearn.ensemble import HistGradientBoostingClassifier as G
def ranker(ex):
    D=[p for q in range(5) if q!=ex for p in pickle.load(open(f'out/place_{q}.pkl','rb'))]
    return G(max_iter=200,learning_rate=.05,max_leaf_nodes=12,min_samples_leaf=40,l2_regularization=1,random_state=0).fit(np.vstack([x for x,_ in D]),np.concatenate([y for _,y in D]))
def pairz(E,hb,f):
    n=len(f);o=~np.eye(n,dtype=bool);nm=lambda S:(S-S[o].mean())/S[o].std();H=np.sqrt(np.stack([x['hist'] for x in f]));H=H@H.T
    t=np.sort(np.where(o,H,-1),1)[:,-10:].mean(1);return nm(scores(E,hb,1))+.7*nm(H-.5*(t[:,None]+t[None]))
def edges(E,hb,f,S,mdl,N):
    n=len(f);iu=sorted([(S[i,j],i,j) for i in range(n) for j in range(i+1,n)],reverse=True)[:N];o=[]
    for s,i,j in iu:
        X,P=cands(E,hb,f,i,j)
        if not len(X):continue
        pr=mdl.predict_proba(X)[:,1]
        for u in np.argsort(-pr)[:4]:o.append((float(s),float(pr[u]),i,j,P[u][0],P[u][1]))
    return o
def assemble(f,ed,minp=.35,mins=1.5,big=8,ov=.03):
    "greedy: strongest join first; a merge must not overlap anything, and gains when other joins independently agree"
    P=[x['pts'][::3]@[1,1j] for x in f];at={i:(i,1+0j,0j) for i in range(len(f))};mem={i:[i] for i in at};used=[]
    by={}
    for e in ed:by.setdefault((e[2],e[3]),[]).append(e)
    def rel(i,j,r,t):  # pose of j's cluster expressed in i's cluster if edge(i<-j)=(r,t)
        _,ri,ti=at[i];_,rj,tj=at[j];R=ri*r/rj;return R,ri*t+ti-R*tj
    def support(ci,cj,R,T):
        s=0;c=0
        for a in mem[ci]:
            for b in mem[cj]:
                for e in by.get((min(a,b),max(a,b)),[]):
                    r,t=(e[4],e[5]) if a<b else (1/e[4],-e[5]/e[4])
                    R2,T2=rel(a,b,r,t);m=P[b].mean()*at[b][1]+at[b][2]
                    if abs(np.angle(R2/R))<.2 and abs((R2-R)*m+T2-T)<45:s+=e[0]*e[1];c+=1;break
        return s,c
    def clash(ci,cj,R,T):
        for a in mem[ci]:
            za=P[a]*at[a][1]+at[a][2]
            for b in mem[cj]:
                zb=(P[b]*at[b][1]+at[b][2])*R+T
                if abs(za.mean()-zb.mean())>np.abs(za-za.mean()).max()+np.abs(zb-zb.mean()).max():continue
                if (inside(za,zb)>7).mean()>ov or (inside(zb,za)>7).mean()>ov or inside(za,[zb.mean()])[0]>0:return True
        return False
    while True:
        best=None
        for s,p,i,j,r,t in ed:
            ci,cj=at[i][0],at[j][0]
            if ci==cj or p<minp or s<mins or len(mem[ci])+len(mem[cj])>big:continue
            if best and s*p*2.5<=best[0]:continue
            R,T=rel(i,j,r,t);g,c=support(ci,cj,R,T)
            if (best is None or g>best[0]) and not clash(ci,cj,R,T):best=(g,ci,cj,R,T,i,j,c)
        if not best:break
        g,ci,cj,R,T,i,j,c=best;used.append((g,i,j,c))
        for b in mem[cj]:at[b]=(ci,at[b][1]*R,at[b][2]*R+T)
        mem[ci]+=mem.pop(cj)
    return at,mem,used
if __name__=='__main__':
    torch.set_num_threads(1);k=int(sys.argv[1]);R=pickle.load(open('prep/solved.pkl','rb'));te,f,E,hb=load(k,R,folds(R));ed=edges(E,hb,f,pairz(E,hb,f),ranker(k),int(sys.argv[2]))
    pickle.dump(ed,open(f'out/edges_{k}.pkl','wb'));print(k,len(ed),flush=True)
