"""teach the picture matcher: python -m look.train (after python -m look.walls)"""
import argparse,multiprocessing as mp,os,pickle,sys,time,zlib
import cv2 as cv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import signs
from .net import Look2,SA,SB,both
from .render import MINO,props
NG=32         # pictures per question: the right one, NS of the same two blocks in a wrong position, and the rest with other blocks
NS=11
def wear(Z,rng):
    "what centuries in a blockyard do: smooth outline, slanted trimmed edges, rounded corners. position in the wall is unchanged"
    m=Z[1];h,w=m.shape;k=int(rng.choice([3,5,7]));n=(cv.GaussianBlur(np.pad(m*255,6),(2*k+1,2*k+1),0)[6:-6,6:-6]>int(rng.integers(120,165)))
    y,x=np.mgrid[:h,:w];x=x/w-.5;y=y/h-.5
    for c,s_,L in((1,0,w),(-1,0,w),(0,1,h),(0,-1,h)):
        cut=min(rng.exponential(2.2),9)/L;t=rng.normal(0,.07)
        n&=(c*x+s_*y+t*(y if c else x))<.5-cut-abs(t)*.5
    for a in(1,-1):
        for b in(1,-1):
            if rng.random()<.6:n&=(a*x+b*y)<1-rng.exponential(.07)
    n=(n&(m>0)).astype(np.uint8)
    return Z if n.sum()<.45*m.sum() or n.sum()<300 else (Z[0]*n,n)+tuple(Z[2:])
class Walls:
    "all blocks in one flat array, so that many workers can share it without each slowly making its own copy"
    def __init__(s,V):
        s.fam=[f for f,_ in V];s.first=np.cumsum([0]+[len(b) for _,b in V]);B=[z for _,b in V for z in b];s.sh=np.array([z[0].shape for z in B],np.int32);s.xy=np.array([(z[2],z[3]) for z in B],np.float64);s.at=np.r_[0,np.cumsum(2*s.sh.prod(1,dtype=np.int64))];s.d=np.empty(s.at[-1],np.uint8)
        for k,z in enumerate(B):n=z[0].size;o=s.at[k];s.d[o:o+n]=z[0].ravel();s.d[o+n:o+2*n]=z[1].ravel()
    def __len__(s):return len(s.fam)
    def block(s,k):h,w=s.sh[k];o=s.at[k];n=int(h)*int(w);return s.d[o:o+n].reshape(h,w),s.d[o+n:o+2*n].reshape(h,w),s.xy[k,0],s.xy[k,1]
    def __getitem__(s,i):return s.fam[i],[s.block(k) for k in range(s.first[i],s.first[i+1])]
def maker(seed,Q,V,G,GR):
    cv.setNumThreads(1);rng=np.random.default_rng(seed);fam=np.array([f=='signs' for f in V.fam]);I1,I2=np.flatnonzero(fam),np.flatnonzero(~fam)
    while True:
        Xa=np.zeros((GR*NG,3,SA,SA),np.float32);Xb=np.zeros((GR*NG,3,SB,SB),np.float32);vt=np.zeros(GR*NG,bool);g=0
        while g<GR:
            pick=lambda:int(rng.choice(I1)) if len(I1) and (rng.random()<.2 or not len(I2)) else int(rng.choice(I2))
            B=V[pick()][1];a=int(rng.integers(len(B)));A=B[a];vert=bool(rng.random()<.6);c=[]
            for b,Z in enumerate(B):
                if b==a:continue
                dx,dy=Z[2]-A[2],Z[3]-A[3];lap=min(A[0].shape[1],dx+Z[0].shape[1])-max(0,dx) if vert else min(A[0].shape[0],dy+Z[0].shape[0])-max(0,dy);d=dy-A[0].shape[0] if vert else dx-A[0].shape[1]
                if lap>=MINO and -14<d<8 and (dy>0 if vert else dx>0):c.append((b,dx,dy))
            if not c:continue
            b,dx,dy=c[rng.integers(len(c))];A=wear(A,rng);Z=wear(B[b],rng);P=props(A[1],Z[1],1,MINO,.94,vert)
            if not len(P):continue
            sl,pe=(0,1) if vert else (1,0);t=np.array([dx,dy]);e=abs(P[:,sl]-t[sl]);ok=np.flatnonzero((e<=1.6)&(abs(P[:,pe]-t[pe])<20))
            if not len(ok):continue
            far=np.flatnonzero(e>=4);nr=np.flatnonzero((e>=4)&(e<14));rows=[(Z,P[rng.choice(ok)])]
            if len(far)<NS:continue
            k=min(len(nr),int(rng.integers(3,8)));u=rng.choice(nr,k,replace=False) if k else nr[:0];w=np.setdiff1d(far,u);rows+=[(Z,P[q]) for q in np.r_[u,rng.choice(w,NS-k,replace=False)]]
            k=0
            while len(rows)<NG and k<200:
                k+=1;W=B if rng.random()<.35 else V[pick()][1];j=int(rng.integers(len(W)))
                if W is B and j in(a,b):continue
                Wj=wear(W[j],rng);P2=props(A[1],Wj[1],3,MINO,.94,vert)
                if W is B and len(P2):P2=P2[(abs(P2[:,:2]-np.array([W[j][2]-B[a][2],W[j][3]-B[a][3]]))>9).any(1)]
                if len(P2):rows.append((Wj,P2[rng.integers(len(P2))]))
            if len(rows)<NG:continue
            s=g*NG;Xa[s:s+NG]=0;Xb[s:s+NG]=0
            for n,(W,p) in enumerate(rows):
                o=int(rng.integers(0,5));both(A,W,int(p[0])+(0 if vert else o),int(p[1])+(o if vert else 0),vert,Xa[s+n],Xb[s+n]);vt[s+n]=vert
            c=Xb[s] if vert else Xb[s].transpose(0,2,1);u=SB//2
            if ((c[0,u-9:u]>.2).sum()<14 or (c[0,u:u+9]>.2).sum()<14) and rng.random()<.93:continue
            g+=1
        N=[signs.broken(G,rng) for _ in range(8*GR)]
        Q.put((Xa.astype(np.float16),Xb.astype(np.float16),vt,np.stack([x[0] for x in N]).astype(np.float16),np.array([x[1] for x in N]),np.array([x[2] for x in N])))
def aug(a,b,v):
    "same change to every picture of a question, so it cannot give the answer away. mirrored carving is as good as the real thing"
    n=len(a)//NG;r=torch.rand(n,4,device=a.device);k=(.6+.9*r[:,0]).repeat_interleave(NG)[:,None,None];p=(.6+.7*r[:,1]).repeat_interleave(NG)[:,None,None];a,b=a.clone(),b.clone()
    for x in(a,b):x[:,0]=(x[:,0]*k).clamp(0,1.2)**p
    f=(r[:,2]<.5).repeat_interleave(NG)[:,None,None,None]
    return tuple(torch.where(f,torch.where(v[:,None,None,None],x.flip(3),x.flip(3)[:,[0,2,1]]),x) for x in(a,b))
def batch(q,dev):return [torch.from_numpy(x).to(dev,non_blocking=True) for x in q]
def main():
    a=argparse.ArgumentParser(prog='python -m look.train');a.add_argument('--work',default='work');a.add_argument('--out',default='look.pt');a.add_argument('--steps',type=int,default=40000);a.add_argument('--groups',type=int,default=24,help='questions per step, 32 pictures each');a.add_argument('--width',type=float,default=2);a.add_argument('--jobs',type=int,default=max(1,(os.cpu_count() or 4)-2));a.add_argument('--every',type=int,default=500);a.add_argument('--lr',type=float,default=2e-3);a.add_argument('--hours',type=float,default=1e9,help='finish within this much training time, even if that means fewer steps');a=a.parse_args()
    dev='cuda' if torch.cuda.is_available() else 'cpu';V=pickle.load(open(f'{a.work}/views.pkl','rb'));G,_=signs.signs();w=tuple(int(x*a.width) for x in(24,48,96,144));torch.manual_seed(0)
    held=lambda f:f!='signs' and zlib.crc32(f.encode())%12==0;T=[v for v in V if not held(v[0])];E=[v for v in V if held(v[0])];E=E or T;A=V[0][1][0];Z=V[0][1][1];T,E=Walls(T),Walls(E);del V;print(dev,len(T),'views to learn from,',len(E),'kept back for testing',flush=True)
    P=props(A[1],Z[1],1,MINO,.94,True);both(A,A,0,0,True,np.zeros((3,SA,SA),np.float32),np.zeros((3,SB,SB),np.float32))       # compile before forking
    Q,QE=mp.Queue(24),mp.Queue(4);W=[mp.Process(target=maker,args=(s+int(time.time())%10**6,Q,T,G,a.groups),daemon=True) for s in range(a.jobs)]+[mp.Process(target=maker,args=(7,QE,E,G,8),daemon=True)];[x.start() for x in W];test=[QE.get() for _ in range(12)];W[-1].terminate()
    net=Look2(w=w).to(dev);opt=torch.optim.AdamW(net.parameters(),a.lr/2,weight_decay=2e-2);it=0;spent=0.;ck=a.out+'.resume'
    if os.path.exists(ck):z=torch.load(ck,map_location=dev,weights_only=False);net.load_state_dict(z['net']);opt.load_state_dict(z['opt']);it=z['it'];spent=z.get('spent',0.);print('carrying on from step',it,flush=True)
    L=[];t0=time.time();half=dev=='cuda' and not torch.cuda.is_bf16_supported(including_emulation=False);sc=torch.amp.GradScaler(dev,enabled=half);ac=lambda:torch.autocast(dev,torch.float16 if half else torch.bfloat16,enabled=dev=='cuda')      # older GPUs only have float16
    done=lambda:max(it/a.steps,(spent+time.time()-t0)/3600/a.hours)
    def rate(p):return a.lr*(.04+.96*(1-np.cos(np.pi*p/.1))/2 if p<.1 else max(1e-4,(1+np.cos(np.pi*min(1,(p-.1)/.9)))/2))       # warm up, then cool down to the end of the run
    def run(q):
        x,b,v,s,sv,k=batch(q,dev);return x.float(),b.float(),v,s.float(),sv,k
    while done()<1:
        for g in opt.param_groups:g['lr']=rate(done())
        net.train();x,b,v,s,sv,k=run(Q.get());x,b=aug(x,b,v)
        with ac():f=net(x,b,v).view(-1,NG);q=net.name(s,sv)
        f,q=f.float(),q.float();h=torch.zeros_like(f);h[:,0]=1;y=torch.zeros(len(f),dtype=torch.long,device=dev);ce=F.cross_entropy(f,y)
        l=ce+.4*F.cross_entropy(f[:,:NS+1],y)+.5*F.binary_cross_entropy_with_logits(f,h,weight=1+h*6)+.25*F.cross_entropy(q,k);opt.zero_grad();sc.scale(l).backward();sc.unscale_(opt);nn.utils.clip_grad_norm_(net.parameters(),5);sc.step(opt);sc.update();it+=1
        if it%10==0:L.append((ce.item(),(f.argmax(1)==0).float().mean().item(),(f[:,:NS+1].argmax(1)==0).float().mean().item(),(q.argmax(1)==k).float().mean().item()))
        if it%a.every==0 or done()>=1:
            net.eval();r=[]
            with torch.no_grad(),ac():
                for q_ in test:x,b,v,s,sv,k=run(q_);f=net(x,b,v).view(-1,NG);r.append(((f.argmax(1)==0).float().mean().item(),(f[:,:NS+1].argmax(1)==0).float().mean().item(),(net.name(s,sv).argmax(1)==k).float().mean().item()))
            m,e=np.mean(L or [(0,0,0,0)],0),np.mean(r,0);L=[];print(f'step {it}  learning: right join of 32 {m[1]:.3f}, right place of 12 {m[2]:.3f}, signs named {m[3]:.3f} | unseen walls: {e[0]:.3f}, {e[1]:.3f}, {e[2]:.3f} | {time.time()-t0:.0f} s, queue {Q.qsize()}',flush=True)
            torch.save(dict(net=net.state_dict(),width=w),a.out+'.part');os.replace(a.out+'.part',a.out);torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),it=it,spent=spent+time.time()-t0),ck+'.part');os.replace(ck+'.part',ck)
    [x.kill() for x in W];sys.stdout.flush();os._exit(0)      # the picture makers never stop by themselves
if __name__=='__main__':main()
