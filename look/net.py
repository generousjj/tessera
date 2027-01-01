"two looks at a seam: close (signs) and wide (figures). the close eye also learns to name broken hieroglyphs"
import numpy as np
import torch
import torch.nn as nn
from .render import render
SA,FA,SB,FB=64,1,48,2
class Norm(nn.Module):
    "joins and single signs share the same eye, but each keeps its own brightness statistics"
    def __init__(s,n):super().__init__();s.join=nn.BatchNorm2d(n);s.sign=nn.BatchNorm2d(n);s.one=False
    def forward(s,x):return s.sign(x) if s.one else s.join(x)
class Eye(nn.Module):
    def __init__(s,w):
        super().__init__();c=lambda i,o,st,k=3:nn.Sequential(nn.Conv2d(i,o,k,stride=st,padding=k//2,bias=False),Norm(o),nn.ReLU());s.a=nn.Sequential(c(4,w[0],2,5),c(w[0],w[1],2));s.b=c(w[1],w[1],1);s.c=c(w[1],w[2],2);s.d=c(w[2],w[2],1);s.d2=c(w[2],w[2],1);s.e=c(w[2],w[3],2);s.f=c(w[3],w[3],1)
    def forward(s,x):
        x=s.a(x);x=x+s.b(x);x=s.c(x);x=x+s.d(x);x=x+s.d2(x);x=s.e(x);x=x+s.f(x);h=x.shape[2]
        return torch.cat([x.mean((2,3)),x.amax((2,3)),x[:,:,h//2-1:h//2+1].mean((2,3))],1)      # whole picture, strongest cue, and the seam itself
class Look2(nn.Module):
    def __init__(s,nsign=1071,w=(24,48,96,144)):
        super().__init__();s.A=Eye(w);s.B=Eye(w);n=3*w[3];s.o=nn.Sequential(nn.Dropout(.15),nn.Linear(2*n,160),nn.ReLU(),nn.Linear(160,1));s.sign=nn.Sequential(nn.Dropout(.1),nn.Linear(n,nsign))
    @staticmethod
    def turn(x,v,up=None):
        "the seam always lies level; the 4th channel says which way is really up"
        x=torch.where(v[:,None,None,None],x,x.transpose(2,3));return torch.cat([x,v[:,None,None,None].float().expand(-1,1,*x.shape[2:])],1)
    def forward(s,a,b,v):return s.o(torch.cat([s.A(s.turn(a,v)),s.B(s.turn(b,v))],1))[:,0]
    def name(s,a,v):
        N=[m for m in s.A.modules() if isinstance(m,Norm)]
        for m in N:m.one=True
        try:return s.sign(s.A(s.turn(a,v)))
        finally:
            for m in N:m.one=False
def both(A,Z,x,y,v,a,b):render(A[0],A[1],Z[0],Z[1],x,y,v,SA,FA,a);render(A[0],A[1],Z[0],Z[1],x,y,v,SB,FB,b)
