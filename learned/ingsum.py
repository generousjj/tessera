import sys
from rend import *
r=[x for p in range(4) for x in pickle.load(open(f'out/ing_{p}.pkl','rb'))]
# average the models that saw the same loose pair; keep the best pose otherwise
C={}
for x in r:
    key=(x[1],x[2]);q=x[4]*1+0;C.setdefault(key,[]).append(x)
def allids(k):return MEM[k] if k[0]=='p' else [k[6:]]
o=[]
for (a,b),L in C.items():
    L.sort(key=lambda x:-x[0]);x=L[0];c=im(x[3])[1]
    sup=[max([y[0] for y in L if y[6]==k and abs(np.angle(y[4]/x[4]))<.2 and abs((y[4]-x[4])*c+y[5]-x[5])<40] or [0]) for k in ({y[6] for y in L} if a[0]!='p' else {x[6]})]
    if a[0]!='p':sup+= [0]*(5-len(sup))
    o.append((float(np.mean(sup)),a,b,x))
o.sort(key=lambda t:-t[0]);sh=lambda k:'P'+str(int(k[7:14])) if k[0]=='p' else str(int(k[-5:]));seen=set();T=[]
for s,a,b,x in o:
    if frozenset((a,b)) in seen:continue
    seen.add(frozenset((a,b)));T.append((s,a,b,x))
pickle.dump(T,open('out/ingtop.pkl','wb'))
for q,(s,a,b,x) in enumerate(T[:36]):print(q,f'{s:.2f}',sh(a),'<-',sh(b),{k:round(x[7][k],2) for k in('nf','gap','cor')})
def pic(t,**k):
    s,a,b,x=t;return comp([(m,1+0j,0j) for m in allids(a)]+[(m,x[4],x[5]) for m in allids(b)],mark=range(len(allids(a)),len(allids(a))+len(allids(b))),**k)
if __name__=='__main__':
    for p in range(3):cv.imwrite(f'ing{p}.jpg',sheet([pic(t,maxs=520) for t in T[p*12:p*12+12]],4,520,[f'{p*12+i} {sh(t[1])}<-{sh(t[2])} {t[0]:.2f}' for i,t in enumerate(T[p*12:p*12+12])]))
