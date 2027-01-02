"photo of a carved block -> line drawing. work in progress: python -m look.photo HOURS, after look.walls"
import sys,time,glob,os
import numpy as np,torch,torch.nn as nn,torch.nn.functional as F,multiprocessing as mp,cv2 as cv
from .fakestone import make,norm,Plates
class Net(nn.Module):
    def __init__(s,b=16):
        super().__init__();c=lambda i,o:nn.Sequential(nn.Conv2d(i,o,3,padding=1,bias=False),nn.BatchNorm2d(o),nn.ReLU(),nn.Conv2d(o,o,3,padding=1,bias=False),nn.BatchNorm2d(o),nn.ReLU());w=[b,2*b,4*b,6*b,8*b];s.d=nn.ModuleList([c(1 if k==0 else w[k-1],w[k]) for k in range(5)]);s.u=nn.ModuleList([c(w[k]+w[k+1],w[k]) for k in range(4)]);s.o=nn.Conv2d(b,1,1)
    def forward(s,x):
        h=[]
        for k,d in enumerate(s.d):x=d(x if k==0 else F.max_pool2d(x,2));h.append(x)
        for k in(3,2,1,0):x=s.u[k](torch.cat([h[k],F.interpolate(x,scale_factor=2,mode='bilinear',align_corners=False)],1))
        return s.o(x)[:,0]
def maker(seed,Q,files):
    cv.setNumThreads(1);rng=np.random.default_rng(seed);P=Plates(files);S=None
    from . import signs;G=signs.signs()[0];n=160
    while True:
        X=[]
        while len(X)<16:
            if rng.random()<.35:
                if S is None or rng.random()<.02:S=signs.wall(G,rng);S=(1-S).astype(np.float32)
                y,x=int(rng.integers(S.shape[0]-n)),int(rng.integers(S.shape[1]-n));d=S[y:y+n,x:x+n]
                if not .02<(d>.45).mean()<.35:continue
            else:d=P.crop(rng,n)
            p,t=make(d,rng);X.append((norm(p),t))
        Q.put((np.stack([a for a,_ in X]).astype(np.float32),np.stack([b for _,b in X]).astype(np.float32)))
if __name__=='__main__':
    hours=float(sys.argv[1]);os.makedirs('work/photo',exist_ok=True);torch.set_num_threads(3);fs=sorted(glob.glob('work/plates/*.jpg'));Q=mp.Queue(12);W=[mp.Process(target=maker,args=(s+int(time.time())%10**6,Q,fs),daemon=True) for s in range(2)];[w.start() for w in W]
    net=Net();opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-3);t0=time.time();it=0;L=[];ck='work/photo/resume.pt'
    if os.path.exists(ck):z=torch.load(ck);net.load_state_dict(z['net']);opt.load_state_dict(z['opt']);it=z['it'];t0-=z['t'];print('carrying on from',it,flush=True)
    elif os.path.exists('work/photo/net.pt'):net.load_state_dict(torch.load('work/photo/net.pt'));it=400;t0-=390
    while (p:=(time.time()-t0)/3600/hours)<1:
        for g in opt.param_groups:g['lr']=2e-3*(min(1,p/.05+.05) if p<.05 else .5+.5*np.cos(np.pi*(p-.05)/.95))+1e-6
        x,y=map(torch.from_numpy,Q.get());f=net(x[:,None]);q=torch.sigmoid(f);l=F.binary_cross_entropy_with_logits(f,y,pos_weight=torch.tensor(2.5))+1-(2*(q*y).sum()+1)/((q+y).sum()+1);opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(net.parameters(),2);opt.step();it+=1;L.append(l.item())
        if it%50==0:print(it,round(np.mean(L[-50:]),3),round(time.time()-t0),'s queue',Q.qsize(),flush=True)
        if it%100==0:torch.save(net.state_dict(),'work/photo/net.pt');torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),it=it,t=time.time()-t0),ck+'.p');os.replace(ck+'.p',ck)
    torch.save(net.state_dict(),'work/photo/net.pt');print('done',it,flush=True);[w.kill() for w in W];os._exit(0)
