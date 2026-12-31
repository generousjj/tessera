import sys
from rend import *
from scipy.spatial import cKDTree
import json
F={f['id']:f for r in S for f in r[1]};F.update({f['id']:f for r in pickle.load(open('prep/open.pkl','rb')) for f in r[1]});C=lambda v:v@[1,1j]
ids=lambda k:MEM[k] if k[0]=='p' else [k[6:]]
G={}
for p in range(4):
    for x in pickle.load(open(f'out/ing_{p}.pkl','rb')):
        a,b=x[1],x[2]
        G.setdefault((a,b),[]).append(x)
Q=[]
for (a,b),L in G.items():
    L.sort(key=lambda x:-x[0]);kept=[];pp=a[0]=='p' and b[0]=='p'
    for x in L:
        if x[0]<(.12 if pp else .05) or len(kept)>=(2 if pp else 4):break
        c=C(F[x[3]]['pts']).mean();w=x[4]*c+x[5]
        if any(abs(w-w0)<45 and abs(np.angle(x[4]/r0))<.26 for w0,r0 in kept):continue
        kept.append((w,x[4]));con=[]
        for l in ids(b):
            z=C(F[l]['pts'])*x[4]+x[5]
            for m in ids(a):
                k=int((cKDTree(F[m]['pts']).query(np.c_[z.real,z.imag])[0]<45).sum())
                if k>=24:con.append((k,m,l))
        for k,m,l in sorted(con,reverse=True)[:2]:Q.append((x[0],a,b,m,l,x[4],x[5]))
Q.sort(key=lambda q:-q[0]);pickle.dump(Q,open('out/sweepq.pkl','wb'));W={i for q in Q for i in q[3:5]};loc={}
for z in('3D_SOLVED.zip','3D_OPEN_DISCOVERY_.zip'):
    for n,s,c in json.load(open(f'dl/r3/{z}.idx')):
        if n.endswith('.obj'):loc[os.path.basename(n)[:-4]]=(z,n,c)
W=[w for w in W if not os.path.exists(f'r3/{w}.obj') and not os.path.exists(f'r3/{w}.npz')];print(len(Q),'fits to test; meshes to get',len(W),sum(loc[w][2] for w in W)/1e6,'MB')
first={};[first.setdefault(i,n) for n,q in enumerate(Q) for i in q[3:5]];json.dump([loc[w][:2] for w in sorted(W,key=first.get)],open('wants.json','w'))
