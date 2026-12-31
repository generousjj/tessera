import sys
from pose3 import *
from tick import seamzoom
import collections
Q,R=pickle.load(open('out/sweep.pkl','rb'));print(collections.Counter(r[3][:70] for r in R if isinstance(r[3],str)))
def find(a,b):
    c=[(float(r[3]['ratio']*r[3]['area']),q,r[3]) for q,r in zip(Q,R) if not isinstance(r[3],str) and {q[3][-3:],q[4][-3:]}=={a,b}];c.sort(key=lambda x:-x[0]);return c[0]
def edge(a,b):
    "2D placement of piece b in piece a's frame, from the 3D fit"
    _,q,s=find(a,b);r,t=to2d(q[4],q[5],q[6],s);A,B=q[3],q[4]
    if A[-3:]==a:return A,B,r,t
    return B,A,np.conj(r),-t*np.conj(r)
