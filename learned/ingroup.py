"search inside each catalogue group: loose->painting, loose->loose, painting->painting"
import sys
from asm import *
from asmrank import train,pred
from catalogue import groups,n
part,NP=int(sys.argv[1]),int(sys.argv[2]);torch.set_num_threads(1);S=pickle.load(open('prep/solved.pkl','rb'));fo=folds(S);O=pickle.load(open('prep/open.pkl','rb'));BAD={'RPf_00784','RPf_00786','RPf_00789'}
gr=lambda s:int(re.search(r'group_(\d+)',s)[1]);loose=[x for r in O for x in r[1] if x['id'] not in BAD]
want=set(g for x in loose for g in groups(n(x['id'])))|{gr(r[0]) for r in S if sum(gr(q[0])==gr(r[0]) for q in S)>1}
R=[r for r in S if gr(r[0]) in want];U={r[0]:[x for x in r[1]] for r in R};U.update({'loose_'+x['id']:[x] for x in loose});cat={k:([gr(k)] if k[0]=='p' else groups(n(U[k][0]['id']))) for k in U}
f=flat([(None,v,None) for v in U.values()]);res=[]
jobs=[(a,b) for a in U for b in U if a!=b and set(cat[a])&set(cat[b])]   # both directions
ks=[k for k in range(5) if k%NP==part]
for k in ks:
    net=Enc('both');net.load_state_dict(torch.load(f'out/both_{k}.pt'));E=embed(net.eval(),f);hb=hubs(E);M=train([q for q in range(5) if q!=k])
    A={}
    for a,b in jobs:
        # solved painting as host: only the model that never trained on it. loose host: every model.
        if a[0]=='p' and fo[a]!=k:continue
        if a[0]!='p' and b[0]=='p':continue
        if a not in A:A[a]=Asm([x['k'] for x in U[a]],f,E,hb)
        for x in U[b]:
            X,P=fitasm(A[a],E,hb,f,x['k'])
            if not len(X):continue
            p=pred(M,X)
            for i in np.argsort(-p)[:4]:
                r,T,_=P[i];pen=0
                for y in U[b]:
                    if y is not x:z=C(y['pts'][::2])*r+T;pen=max(pen,A[a].depth(z).max(),A[a].depth(fillpts(z)).max())
                if pen<16:res.append((float(p[i]),a,b,x['id'],r,T,k,dict(zip(FN,X[i].tolist()))))
pickle.dump(res,open(f'out/ing_{part}.pkl','wb'));print(part,len(jobs),len(res),flush=True)
