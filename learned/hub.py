import sys
from seam import *
@torch.no_grad()
def hubs(E,k=30):
    "how well does each edge stretch match its k best strangers? generic plaster/straight edges -> high"
    U=torch.cat([e[0] for e in E]);V=torch.cat([e[1] for e in E]);own=torch.cat([torch.full((len(e[0]),),i) for i,e in enumerate(E)]);a=[];b=[]
    for q in range(0,len(U),2000):
        for X,Y,o in((U,V,a),(V,U,b)):
            S=X[q:q+2000]@Y.T;S.masked_fill_(own[q:q+2000][:,None]==own[None],-1);o.append(S.topk(k,1)[0].mean(1))
    n=[len(e[0]) for e in E];return list(zip(torch.cat(a).split(n),torch.cat(b).split(n)))
@torch.no_grad()
def scores(E,hb,lam,K=(5,10)):
    n=len(E);S=np.full((n,n),-9.)
    for i in range(n):
        for j in range(i+1,n):
            A=E[i][0]@E[j][1].T-lam*(hb[i][0][:,None]+hb[j][1][None])/2;p,m=A.shape
            D=A[torch.arange(p)[:,None],(torch.arange(p)[:,None]+torch.arange(m))%m];L=max(K);C=torch.cat([torch.zeros(1,m),torch.cat([D,D[:L]],0).cumsum(0)],0)
            S[i,j]=S[j,i]=sum(((C[min(k,p):min(k,p)+p]-C[:p])/k).max().item() for k in K)/2
    return S
if __name__=='__main__':
    torch.set_num_threads(1);k=int(sys.argv[1]);R=pickle.load(open('prep/solved.pkl','rb'));fo=folds(R);te=[r for r in R if fo[r[0]]==k];f=flat(te);G=[x['group'] for x in f];ad=adj(te)
    net=Enc('both');net.load_state_dict(torch.load(f'out/both_{k}.pt'));E=embed(net.eval(),f);hb=hubs(E);n=len(f)
    H=np.sqrt(np.stack([x['hist'] for x in f]));H=H@H.T;o=~np.eye(n,dtype=bool);nm=lambda S:(S-S[o].mean())/S[o].std()
    def loc(H,k=10):  # same idea for whole-piece paint
        t=np.sort(np.where(o,H,-1),1)[:,-k:].mean(1);return H-.5*(t[:,None]+t[None])
    r={}
    for lam in(0,.5,1):
        S=scores(E,hb,lam);pickle.dump(S,open(f'out/hub_{k}_{lam}.pkl','wb'))
        for nme,X in(('',0),('+.7hist',.7*nm(H)),('+.7hist_loc',.7*nm(loc(H)))):r[f'lam{lam}{nme}']=metrics(nm(S)+X,ad,G)
    pickle.dump(r,open(f'out/hub_{k}.res','wb'))
