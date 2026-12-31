"fold confirmed joins into their paintings, so the next search sees bigger targets"
import sys
from newj import *
import copy
def T2(p,q):return p[0]*q[0],p[0]*q[1]+p[1]     # p after q
def build(joins,new):
    "joins: (placed piece, piece it attaches to) in order; new: names for loose-only assemblies by seed piece"
    base={};G=copy.deepcopy(S);O=pickle.load(open('prep/open.pkl','rb'));L={x['id'][-3:]:x for r in O for x in r[1]};where={x['id'][-3:]:g for g,fs,_ in G for x in fs};used=set()
    for seed,name in new.items():G.append((name,[L[seed]],[]));where[seed]=name;used.add(seed)
    for a,b in joins:
        A,B,r,t=edge(b,a);p=T2(base.get(b,(1+0j,0j)),(r,t));base[a]=p;x=copy.deepcopy(L[a]);C=lambda v:v@[1,1j]
        z=C(x['pts'])*p[0]+p[1];m=C(x['nrm'])*p[0];x['pts']=np.stack([z.real,z.imag],1).astype(np.float32);x['nrm']=np.stack([m.real,m.imag],1).astype(np.float32)
        g=next(q for q in G if q[0]==where[b]);x['idx']=900+len(g[1]);g[1].append(x);where[a]=where[b];used.add(a)
    O=[(g,[x for x in fs if x['id'][-3:] not in used],a) for g,fs,a in O];LN=pickle.load(open('prep/lines.pkl','rb'))
    for a,(r,t) in base.items():
        k='RPf_00'+a if len(a)==3 else a;l=LN[k]
        if len(l):
            for c in(0,2):z=(l[:,c]+1j*l[:,c+1])*r+t;l[:,c],l[:,c+1]=z.real,z.imag
    return G,O,LN,{'RPf_00'+a:p for a,p in base.items()}
if __name__=='__main__':
    J=[('766','767'),('937','940'),('774','776'),('939','934'),('927','919'),('932','927'),('936','925'),('933','928'),('938','933'),('762','763')]
    G,O,LN,B=build(J,{'928':'puzzle_0000928_RP_group_83','763':'puzzle_0000763_RP_group_73'});os.makedirs('r2/prep',exist_ok=True);pickle.dump(G,open('r2/prep/solved.pkl','wb'));pickle.dump(O,open('r2/prep/open.pkl','wb'));pickle.dump(LN,open('r2/prep/lines.pkl','wb'));pickle.dump(B,open('r2/base.pkl','wb'));print({k:(round(float(np.degrees(np.angle(v[0]))),1)) for k,v in B.items()})
    # overlap sanity
    for g in ('puzzle_0000107_RP_group_83','puzzle_0000928_RP_group_83','puzzle_0000108_RP_group_83','puzzle_0000094_RP_group_73'):
        fs=next(q for q in G if q[0]==g)[1];print(g,[x['id'][-3:] for x in fs])
