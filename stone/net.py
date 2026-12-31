"edge encoder: which stretch of one block continues which stretch of another"
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
class Enc3(nn.Module):
    def __init__(s,d=96):
        super().__init__();cb=lambda a,b,st:[nn.Conv2d(a,b,3,stride=st,padding=1),nn.BatchNorm2d(b),nn.ReLU()]
        s.c=nn.Sequential(*cb(4,32,1),*cb(32,48,2),*cb(48,64,2),nn.Flatten(),nn.Dropout(.2),nn.Linear(1536,128));s.w=nn.Sequential(*cb(4,32,1),*cb(32,48,2),*cb(48,64,2),nn.Flatten(),nn.Dropout(.2),nn.Linear(1536,128))
        s.s=nn.Sequential(nn.Conv1d(2,32,5,padding=2),nn.BatchNorm1d(32),nn.ReLU(),nn.Conv1d(32,48,5,stride=2,padding=2),nn.BatchNorm1d(48),nn.ReLU(),nn.Flatten(),nn.Linear(576,96));s.o=nn.Sequential(nn.ReLU(),nn.Linear(355,192),nn.ReLU(),nn.Linear(192,d));s.t=nn.Parameter(torch.tensor(2.5))
    def forward(s,st,sh,up):return F.normalize(s.o(torch.cat([s.c(st[:,:4]),s.w(st[:,4:]),s.s(sh),up],1)),dim=1)
def upv(n,known):
    "outward direction of the edge, only if up is known"
    return torch.cat([n*known[:,None],known[:,None]],1)
@torch.no_grad()
def embed3(net,f,up,jitter=0.,seed=0):
    rng=np.random.default_rng(seed);E=[]
    for x in f:
        st=torch.from_numpy(x['strip'][::2].astype(np.float32));sh=torch.from_numpy(x['shape'][::2]);a=np.radians(rng.uniform(-1,1)*jitter);n=torch.from_numpy((x['nrm'][::2]@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])).astype(np.float32));k=torch.full((len(st),),float(up))
        E.append((net(st,sh,upv(n,k)),net(st.flip(-1),-sh.flip(-1),upv(-n,k)).flip(0)))
    return E
@torch.no_grad()
def hubs(E,k=30):
    "how well does each edge stretch match its k best strangers? generic plaster/straight edges -> high"
    U=torch.cat([e[0] for e in E]);V=torch.cat([e[1] for e in E]);own=torch.cat([torch.full((len(e[0]),),i) for i,e in enumerate(E)]);a=[];b=[]
    for q in range(0,len(U),2000):
        for X,Y,o in((U,V,a),(V,U,b)):
            S=X[q:q+2000]@Y.T;S.masked_fill_(own[q:q+2000][:,None]==own[None],-1);o.append(S.topk(min(k,S.shape[1]),1)[0].mean(1))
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
