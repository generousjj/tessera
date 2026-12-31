import sys
from cand3 import verdict
import pickle
Q,R=pickle.load(open('out/sweep.pkl','rb'));sh=lambda k:'P'+str(int(k[7:14])) if k[0]=='p' else str(int(k[-5:]));o=[]
for q,r in zip(Q,R):
    if isinstance(r[3],str):continue
    o.append((float(r[3]['ratio']),verdict(r[3]),q,r[3]))
o.sort(key=lambda x:-x[0]);seen={}
print(len(o),{v:sum(x[1]==v for x in o) for v in('PASS','weak','fail')})
for ra,v,q,s in o:
    key=frozenset(q[3:5])
    if v=='fail' or key in seen:continue
    seen[key]=1;print(v,f'{ra:.2f}',sh(q[1]),'<-',sh(q[2]),'|',q[3][-3:],q[4][-3:],f"2D {q[0]:.2f} area {s['area']:.0f} of {s['of']:.2f} step {s['step']:.1f} tilt {s['tilt']:.1f} move {s['move']:.1f} back {s['back']}")
