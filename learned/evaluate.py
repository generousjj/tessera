"""Held-out check: are the most confident joins true, and are they placed correctly?"""
from multi import *
R=pickle.load(open('prep/solved.pkl','rb'));fo=folds(R);a=[];b=[]
for k in range(5):
    if not os.path.exists(f'out/edges_{k}.pkl'):continue
    te=[r for r in R if fo[r[0]]==k];f=flat(te);T={tuple(sorted(x)) for x in adj(te)};d={}
    for s,p,i,j,r,t in pickle.load(open(f'out/edges_{k}.pkl','rb')):
        if (i,j) not in d or p>d[i,j][0]:d[i,j]=(p,r,t)
    for x in sorted(d,key=lambda x:-d[x][0])[:20]:
        p,r,t=d[x];c=f[x[1]]['pts'].mean(0)@[1,1j];a.append(x in T);b.append(x in T and abs(np.angle(r))<.26 and abs(c*r+t-c)<max(40,.25*f[x[1]]['area']**.5))
print(f'top 20 per fold, {len(a)} joins: {np.mean(a):.0%} true neighbours, {np.mean(b):.0%} also placed correctly')
