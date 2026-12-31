import sys
from cand3 import *
if __name__=='__main__':
    Q=pickle.load(open('out/sweepq.pkl','rb'));I=sorted({i for q in Q for i in q[3:5]});have=lambda i:os.path.exists(f'r3/{i}.obj') or os.path.exists(f'r3/{i}.npz')
    print('missing',[i for i in I if not have(i)]);
    def pre(i):load(i);return 1
    with mp.get_context('fork').Pool(4) as P:P.map(pre,[i for i in I if have(i)],chunksize=1)
    Q=[q for q in Q if have(q[3]) and have(q[4])];R=[]
    with mp.get_context('fork').Pool(4) as P:
        for r in P.imap(job,[(n,q[3],q[4],q[5],q[6]) for n,q in enumerate(Q)],chunksize=1):
            R.append(r)
            if len(R)%25==0 or len(R)==len(Q):pickle.dump((Q[:len(R)],R),open('out/sweep.pkl','wb'));print(len(R),flush=True)
