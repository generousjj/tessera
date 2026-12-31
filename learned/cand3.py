import sys
from fit3 import *
import pickle,multiprocessing as mp
def job(j):
    lab,a,b,r,T=j
    try:x,o,p=test(a,b,r,T);s=summ(x,o);s.update(R=x['R'],t=x['t']);return lab,a,b,s
    except Exception as e:return lab,a,b,repr(e)
def verdict(s):return 'PASS' if s['ratio']>=1.5 and s['of']>=.45 and abs(s['tilt'])<12 else 'weak' if s['ratio']>=1.2 and s['of']>=.4 and s['tilt']<20 else 'fail'
def runall(J):
    with mp.get_context('fork').Pool(4) as P:return P.map(job,J,chunksize=1)
