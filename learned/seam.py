import pickle,sys,time,json,os,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
from scipy.spatial import cKDTree
def flat(R):
    fr=[f for r in R for f in r[1]];
    for i,f in enumerate(fr):f['k']=i
    return fr
def adj(R):
    o=[]
    for g,fs,a in R:
        d={f['idx']:f['k'] for f in fs};o+= [(d[x],d[y]) for x,y in a if x in d and y in d]
    return o
def folds(R,n=5):
    "whole reconstructions per fold, balanced by fragment count"
    s=[0]*n;out={}
    for r in sorted(R,key=lambda r:(-len(r[1]),r[0])):k=int(np.argmin(s));s[k]+=len(r[1]);out[r[0]]=k
    return out
def positives(fr,ad,gap=45):
    o=[]
    for a,b in ad+[(b,a) for a,b in ad]:
        A,B=fr[a],fr[b];d,j=cKDTree(B['pts']).query(A['pts']);ok=(d<gap)&((A['nrm']*B['nrm'][j]).sum(1)<-.5)
        o.append(np.c_[np.full(ok.sum(),a),np.flatnonzero(ok),np.full(ok.sum(),b),j[ok]])
    return [x for x in o if len(x)]
class Enc(nn.Module):
    def __init__(s,mode,d=64):
        super().__init__();s.mode=mode
        s.c=nn.Sequential(nn.Conv2d(4,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.Conv2d(32,48,3,stride=2,padding=1),nn.BatchNorm2d(48),nn.ReLU(),nn.Conv2d(48,64,3,stride=2,padding=1),nn.BatchNorm2d(64),nn.ReLU(),nn.Flatten(),nn.Dropout(.2),nn.Linear(64*4*6,128))
        s.s=nn.Sequential(nn.Conv1d(2,32,5,padding=2),nn.BatchNorm1d(32),nn.ReLU(),nn.Conv1d(32,48,5,stride=2,padding=2),nn.BatchNorm1d(48),nn.ReLU(),nn.Flatten(),nn.Linear(48*12,128))
        s.o=nn.Sequential(nn.ReLU(),nn.Linear(256,d));s.t=nn.Parameter(torch.tensor(2.5))
    def forward(s,st,sh):
        c=s.c(st) if s.mode!='shape' else torch.zeros(len(st),128)
        h=s.s(sh) if s.mode!='color' else torch.zeros(len(st),128)
        return F.normalize(s.o(torch.cat([c,h],1)),dim=1)
def rev(st,sh):return st.flip(-1),-sh.flip(-1)
def aug(st,sh):
    n=len(st);m=st[:,3:];c=st[:,:3]*(1+.12*torch.randn(n,3,1,1))+torch.tensor([.12,.04,.05])[None,:,None,None]*torch.randn(n,3,1,1)
    k=int(torch.randint(0,3,(1,)));c=torch.cat([c[:,:,k:],c[:,:,-1:].expand(-1,-1,k,-1)],2)
    return torch.cat([c*m,m],1),sh+.05*torch.randn_like(sh)
def train(fr,ad,mode,steps,seed=0,bs=384,log=False):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);P=positives(fr,ad)
    ST=[torch.from_numpy(f['strip'].astype(np.float32)) for f in fr];SH=[torch.from_numpy(f['shape']) for f in fr]
    gid=np.array([hash(fr[p[0,0]]['group']) for p in P]);by=[np.flatnonzero(gid==g) for g in np.unique(gid)];w=np.array([len(b) for b in by])**.5;w/=w.sum()
    net=Enc(mode);opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-2);sch=torch.optim.lr_scheduler.OneCycleLR(opt,4e-3,total_steps=steps)
    for it in range(steps):
        # 12 reconstructions/batch, several seams each -> negatives include same-ceiling lookalikes
        q=[]
        for g in rng.choice(len(by),12,p=w):
            for s in rng.choice(by[g],4):q.append(P[s][rng.integers(0,len(P[s]),bs//48)])
        q=np.concatenate(q);a=torch.stack([ST[x][i] for x,i in q[:,:2]]);ash=torch.stack([SH[x][i] for x,i in q[:,:2]])
        b=torch.stack([ST[x][i] for x,i in q[:,2:]]);bsh=torch.stack([SH[x][i] for x,i in q[:,2:]])
        x=net(*aug(a,ash));y=net(*aug(*rev(b,bsh)));S=x@y.T*net.t.exp()
        pa=np.stack([fr[x]['pts'][i] for x,i in q[:,:2]]);near=(q[:,0][:,None]==q[:,0])&(q[:,2][:,None]==q[:,2])&(np.linalg.norm(pa[:,None]-pa,axis=2)<40);np.fill_diagonal(near,False)
        S=S.masked_fill(torch.from_numpy(near),-1e4);t=torch.arange(len(q));l=(F.cross_entropy(S,t)+F.cross_entropy(S.T,t))/2
        opt.zero_grad();l.backward();opt.step();sch.step()
        if log and it%50==0:print(it,round(l.item(),3),flush=True)
    return net.eval()
@torch.no_grad()
def embed(net,fr,stride=2):
    o=[]
    for f in fr:
        s=torch.from_numpy(f['strip'][::stride].astype(np.float32));h=torch.from_numpy(f['shape'][::stride]);o.append((net(s,h),net(*rev(s,h)).flip(0)))
    return o
@torch.no_grad()
def pairscore(E,i,j,K=(5,10)):
    "best run where i's edge and j's reversed edge agree continuously; both directions"
    A=E[i][0]@E[j][1].T;n,m=A.shape;L=max(K)
    r=(torch.arange(n)[:,None]+torch.arange(L))%n
    out=[]
    # shear: D[s,t]=A[s,(s+t)%m]
    D=A[torch.arange(n)[:,None],(torch.arange(n)[:,None]+torch.arange(m))%m]
    C=torch.cat([D,D[:L]],0).cumsum(0);C=torch.cat([torch.zeros(1,m),C],0)
    for k in K:
        k=min(k,n,m);V=(C[k:k+n]-C[:n])/k;v,ix=V.flatten().max(0);out.append((v.item(),ix.item()//m,ix.item()%m))
    return out
def allscores(E,k=10):
    n=len(E);S=np.full((n,n),-9.)
    for i in range(n):
        for j in range(i+1,n):S[i,j]=S[j,i]=sum(p[0] for p in pairscore(E,i,j))/2
    return S
def metrics(S,truth,group):
    n=len(S);T=np.zeros((n,n),bool)
    for a,b in truth:T[a,b]=T[b,a]=True
    r1=r5=r10=0;c=0;rr=0
    for i in range(n):
        if not T[i].any():continue
        s=S[i].copy();s[i]=-1e9;o=np.argsort(-s,kind='stable')[:n-1];h=np.flatnonzero(T[i][o])[0]+1;c+=1;r1+=h<=1;r5+=h<=5;r10+=h<=10;rr+=1/h
    ap=[]
    for g in set(group):
        q=[i for i in range(n) if group[i]==g];iu=[(a,b) for x,a in enumerate(q) for b in q[x+1:]];y=np.array([T[a,b] for a,b in iu])
        if not y.sum():continue
        y=y[np.argsort([-S[a,b] for a,b in iu],kind='stable')];ap.append((len(q),float((np.cumsum(y)/np.arange(1,len(y)+1))[y].sum()/y.sum())))
    return dict(n=c,top1=r1/c,top5=r5/c,top10=r10/c,MRR=rr/c,groupAP=ap)
if __name__=='__main__':
    os.makedirs('out',exist_ok=True);mode,ks,steps=sys.argv[1],[int(x) for x in sys.argv[2].split(',')],int(sys.argv[3]);torch.set_num_threads(int(os.environ.get('NT','1')))
    R=pickle.load(open('prep/solved.pkl','rb'));fr=flat(R);fo=folds(R)
    for k in ks:
        t=time.time();tr=[r for r in R if fo[r[0]]!=k];te=[r for r in R if fo[r[0]]==k]
        ftr=flat(tr);net=train(ftr,adj(tr),mode,steps,log=len(ks)==1);t1=time.time();fte=flat(te);E=embed(net,fte);S=allscores(E);M=metrics(S,adj(te),[f['group'] for f in fte])
        torch.save(net.state_dict(),f'out/{mode}_{k}.pt');pickle.dump((S,M,[f['id'] for f in fte]),open(f'out/{mode}_{k}.pkl','wb'))
        print(mode,k,{a:round(b,3) for a,b in M.items() if a!='groupAP'},'groupAP',round(np.mean([a for n,a in M['groupAP']]),3),f'train {t1-t:.0f}s eval {time.time()-t1:.0f}s',flush=True)
