import sys
from cand3 import *
from rend import *
def to2d(i,r,T,s,free=True):
    "3D solution -> 2D placement in px: fit a rigid 2D motion to the moved points"
    c,n,a=world(i,r,T);q=c[::50];p=(q@s['R'].T+s['t'])*6;c0=world(i)[0][::50]*6;z=c0[:,0]+1j*c0[:,2];w=p[:,0]+1j*p[:,2];a0,b0=w.mean(),z.mean();rr=np.vdot(z-b0,w-a0);rr/=abs(rr);return rr,a0-rr*b0
