"""train the matcher on your own whole reliefs: python -m stone.train WALLS --kind photo --out weights
WALLS holds one 3D scan per intact relief (GLB, OBJ, PLY, STL). Names that share the text before '__' stay in the same fold.
Accuracy is always measured on reliefs the network has not seen."""
import argparse,collections,csv,multiprocessing as mp,os,pickle,time
import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F
from . import blocks,joins,net as N,place,synth
from .__main__ import quiet
GAP={'small':10.,'medium':30.,'large':60.}
def heights(p,W=2600):
    "face-on height map of a whole relief, about 3.2 million px"
    _,z,M,s=blocks.facemap(p,500);W=int(min(W*2,500*1800/np.sqrt(M.sum())));C,z,M,s=blocks.facemap(p,W);w=M.astype(np.float32);z=np.where(M,z,0).astype(np.float32);m=cv.morphologyEx(M.astype(np.uint8),cv.MORPH_CLOSE,np.ones((9,9),np.uint8));z=cv.medianBlur(np.where(M,z,cv.GaussianBlur(z,(0,0),3)/np.maximum(cv.GaussianBlur(w,(0,0),3),1e-3)).astype(np.float32),5)
    return dict(z=z,m=m,c=cv.cvtColor(C,cv.COLOR_BGR2GRAY) if C.any() and C[M].std()>3 else None)
def drawing(p,mm,ppm=1.18):
    "a scanned line drawing of a whole wall, at the working scale (1.18 px per mm, so a block is about 250 px across). mm: mm per px"
    a=cv.imread(p,0);f=mm*ppm;a=cv.resize(a,None,fx=f,fy=f,interpolation=cv.INTER_AREA if f<1 else cv.INTER_CUBIC).astype(np.float32)/255;k=cv.resize((a<.75).astype(np.float32),None,fx=.25,fy=.25,interpolation=cv.INTER_AREA);k=cv.copyMakeBorder((k>.02).astype(np.uint8),60,60,60,60,cv.BORDER_CONSTANT,value=0);E=lambda n:cv.getStructuringElement(cv.MORPH_ELLIPSE,(n,n));k=cv.morphologyEx(cv.morphologyEx(k,cv.MORPH_CLOSE,E(75)),cv.MORPH_OPEN,E(41));k=cv.erode(k,E(13))[60:-60,60:-60];m=cv.resize(k,(a.shape[1],a.shape[0]),interpolation=cv.INTER_NEAREST);n,L,st,_=cv.connectedComponentsWithStats(m);big=st[1:,4].max();m=np.isin(L,1+np.flatnonzero(st[1:,4]>.15*big)).astype(np.uint8);c=cv.findContours(m,0,2)[0];m=cv.drawContours(np.zeros_like(m),c,-1,1,-1);x,y,w,h=cv.boundingRect(m);return dict(z=a[y:y+h,x:x+w],m=m[y:y+h,x:x+w],c=None)
def positives(f,ad,gap=85):
    from scipy.spatial import cKDTree
    o=[]
    for a,b in ad+[(b,a) for a,b in ad]:
        A,B=f[a],f[b];d,j=cKDTree(B['pts']).query(A['pts']);ok=(d<gap)&((A['nrm']*B['nrm'][j]).sum(1)<-.5)
        if ok.any():o.append(np.c_[np.full(ok.sum(),a),np.flatnonzero(ok),np.full(ok.sum(),b),j[ok]])
    return o
def style(kind,n):return ('strips','strips','masonry','broken')[n%4] if kind=='drawing' else 'masonry' if n%2 else 'broken'
def view(a):
    "one breaking of one wall, saved as training strips"
    cv.setNumThreads(1);i,p,kind,gap,seed,cam,out=a
    try:_,f,ad=synth.wall(i,pickle.load(open(p,'rb')),kind,gap,.1,np.random.default_rng(seed),cam)
    except Exception as e:return print(i,repr(e)[:100])
    for x in f:                                # every second sample is plenty, and halves the disk needed
        for k in('strip','shape','pts','nrm'):x[k]=x[k][::2]
    P=positives(f,ad)
    if not P:return
    o=np.r_[0,np.cumsum([len(x['pts']) for x in f])];np.savez(out,strip=np.concatenate([x['strip'] for x in f]),**{k:np.concatenate([x[k] for x in f]) for k in('shape','pts','nrm')},pair=np.concatenate([np.c_[o[q[:,0]]+q[:,1],o[q[:,2]]+q[:,3]] for q in P]),pid=np.concatenate([np.full(len(q),n) for n,q in enumerate(P)]),id=i);return out
def table(files,work):
    L=[len(np.load(p)['shape']) for p in files];off=np.r_[0,np.cumsum(L)];S=np.memmap(f'{work}/strips.bin',np.float16,'w+',shape=(off[-1],8,14,24));M=collections.defaultdict(list);c=0
    for w,p in enumerate(files):
        z=np.load(p);S[off[w]:off[w+1]]=z['strip'];[M[k].append(z[k]) for k in('shape','pts','nrm')];M['pair'].append(z['pair']+off[w]);M['pid'].append(z['pid']+c);c+=z['pid'].max()+1;M['wall'].append(np.full(len(z['pair']),w));M['ids'].append([str(z['id'])]);os.remove(p)
    return {k:np.concatenate(v) for k,v in M.items()}
def drop(st,sh):
    "brightness changes and stone lost from the edge"
    n=len(st);o=[]
    for q,most in((0,3),(4,2)):
        m=st[:,q+3:q+4];c=st[:,q:q+3]*(1+.12*torch.randn(n,3,1,1));k=int(torch.randint(0,most,(1,)));c=torch.cat([c[:,:,k:],c[:,:,-1:].expand(-1,-1,k,-1)],2);o+=[c*m,m]
    return torch.cat(o,1),sh+.05*torch.randn_like(sh)
def mirror(s,h,n):return s.flip(-1),torch.stack([-h[:,0].flip(-1),h[:,1].flip(-1)],1),n*torch.tensor([-1.,1.])
def fitnet(a):
    "contrastive training: a stretch of edge should pick out the stretch that faced it across the break"
    k,steps,work,out,keep=a;torch.set_num_threads(1);torch.manual_seed(k);rng=np.random.default_rng(k);z=pickle.load(open(f'{work}/meta.pkl','rb'));SH,NR,PT,ids=z['shape'],z['nrm'].astype(np.float32),z['pts'],z['ids'];S=np.memmap(f'{work}/strips.bin',np.float16,'r',shape=(len(SH),8,14,24));ok=np.isin(ids,list(keep))[z['wall']];pair,pid,wl=z['pair'][ok],z['pid'][ok],z['wall'][ok]
    _,st=np.unique(pid,return_index=True);en=np.r_[st[1:],len(pid)];pw=wl[st];by=[np.flatnonzero(pw==w) for w in np.unique(pw)];w=np.array([len(b) for b in by])**.5;mo=np.array([ids[pw[b[0]]] for b in by]);w/=np.array([w[mo==m].sum() for m in mo])**.5;w/=w.sum();net=N.Enc3();opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=2e-2);sch=torch.optim.lr_scheduler.OneCycleLR(opt,4e-3,total_steps=steps);L=[];t0=time.time()
    def get(ix):a=np.radians(rng.normal(0,4,len(ix)));n=NR[ix];n=np.c_[n[:,0]*np.cos(a)-n[:,1]*np.sin(a),n[:,0]*np.sin(a)+n[:,1]*np.cos(a)].astype(np.float32);return torch.from_numpy(np.stack([S[i] for i in ix]).astype(np.float32)),torch.from_numpy(SH[ix]),torch.from_numpy(n)
    for it in range(steps):
        q=[];o=[]
        for g in rng.choice(len(by),8,p=w):
            for s in rng.choice(by[g],8):q.append(pair[rng.integers(st[s],en[s],7)]);o+=[s]*7
        q=np.concatenate(q);o=np.array(o);kn=torch.full((len(q),),float(it%2));a,b=get(q[:,0]),get(q[:,1])
        if rng.random()<.5:a,b=mirror(*a),mirror(*b)
        x=net(*drop(*a[:2]),N.upv(a[2],kn));y=net(*drop(b[0].flip(-1),-b[1].flip(-1)),N.upv(-b[2],kn));M=x@y.T*net.t.exp();pa=PT[q[:,0]];near=(o[:,None]==o)&(np.linalg.norm(pa[:,None]-pa,axis=2)<40);np.fill_diagonal(near,False);M=M.masked_fill(torch.from_numpy(near),-1e4);t=torch.arange(len(q));l=(F.cross_entropy(M,t)+F.cross_entropy(M.T,t))/2;opt.zero_grad();l.backward();opt.step();sch.step();L.append(l.item())
        if it%250==249 or it==steps-1:print(f'net {k} step {it+1} loss {np.mean(L[-100:]):.3f} {time.time()-t0:.0f}s',flush=True);torch.save(net.state_dict(),out)
def scramble(f,rng,up):
    "forget where every block came from. returns the true way back"
    T=[]
    for j,x in enumerate(f):a=np.radians(rng.uniform(-4,4) if up else rng.uniform(0,360));r=complex(np.exp(1j*a));c=complex(joins.C(x['pts']).mean());f[j]=place.move(x,r,-c*r);T.append((r.conjugate(),c))
    return T
def right(p,j,T,f):return abs(p[0]*T[0]+p[1]-T[1])<max(40,.25*f[j]['area']**.5) and abs(np.angle(p[0]*np.conj(T[0]),deg=True))<15
def pile(walls,data,gap,seed,cam):
    rng=np.random.default_rng(seed);f=[];ad=[];wl=[]
    for n,i in enumerate(walls):
        _,o,a=synth.wall(i,pickle.load(open(data[i],'rb')),style(cam,n+seed),GAP[gap],.12,rng,cam);ad+=[(x+len(f),y+len(f)) for x,y in a];wl+=[n]*len(o);f+=o
    return f,ad,wl
def patches(a):
    "small known clusters + one block that belongs, and decoys"
    k,gap,up,walls,data,cam,netp,seed=a;cv.setNumThreads(1);torch.set_num_threads(1);place.configure(gap,up);f,ad,wl=pile(walls,data,gap,seed,cam);net=N.Enc3();net.load_state_dict(torch.load(netp,weights_only=True));E=N.embed3(net.eval(),f,up,4.);hb=N.hubs(E);rng=np.random.default_rng(seed);nb=collections.defaultdict(set);o=[]
    for x,y in ad:nb[x].add(y);nb[y].add(x)
    def grow(s,n,ban):
        c=[s]
        while len(c)<n and (q:=sorted({b for a in c for b in nb[a]}-set(c)-ban)):c.append(int(rng.choice(q)))
        return c
    for j in range(len(f)):
        if not nb[j]:continue
        n=int(rng.choice([1,1,2,3,5,8]));P=[(grow(int(rng.choice(sorted(nb[j]))),n,{j}),1)];far=[q for q in range(len(f)) if wl[q]==wl[j] and q!=j and q not in nb[j]];oth=[q for q in range(len(f)) if wl[q]!=wl[j]]
        for z,ban in((far,{j}|nb[j]),(oth,set())):
            if z:P.append((grow(int(rng.choice(z)),n,ban),0))
        c=joins.C(f[j]['pts']).mean()
        for ms,y in P:X,Q=place.fitasm(place.Asm(ms,f,E,hb),E,hb,f,j);o.append((None,None,y,X,np.array([bool(y) and abs(c*q[0]+q[1]-c)<max(40,.25*f[j]['area']**.5) and abs(np.angle(q[0],deg=True))<15 for q in Q],bool)))
    return k,o
def pairs(a):
    "a mixed pile, every likely pair tried"
    from .__main__ import G,one
    k,gap,up,walls,data,cam,netp,seed,M=a;cv.setNumThreads(1);torch.set_num_threads(1);place.configure(gap,up);f,ad,wl=pile(walls,data,gap,seed,cam);net=N.Enc3();net.load_state_dict(torch.load(netp,weights_only=True));E=N.embed3(net.eval(),f,up,4.);hb=N.hubs(E);T=scramble(f,np.random.default_rng(seed),up);S=np.array(N.scores(E,hb,1.));np.fill_diagonal(S,-99);rk=np.argsort(np.argsort(-S,1),1);G.update(f=f,E=E,hb=hb,S=S,rk=rk,M=M,top=16);o=[x for i in range(len(f)) for x in one(i)];y=np.array([wl[x[0]]==wl[x[1]] and right(joins.mul(T[x[0]],(x[3],x[4])),x[1],T[x[1]],f) for x in o]);return k,joins.feats(o),y
def main():
    a=argparse.ArgumentParser(prog='python -m stone.train');a.add_argument('walls');a.add_argument('--kind',choices=['photo','scan','drawing'],default='photo');a.add_argument('--scale',help='CSV with columns file,mm_per_px (drawings only)');a.add_argument('--out',default='weights');a.add_argument('--work',default='work');a.add_argument('--steps',type=int,default=4000);a.add_argument('--views',type=int,default=8);a.add_argument('--folds',type=int,default=4);a.add_argument('--gaps',default='small,medium,large');a.add_argument('--up',default='1,0',help='train for up known (1), unknown (0) or both');a.add_argument('--jobs',type=int,default=os.cpu_count());a=a.parse_args();os.makedirs(a.work,exist_ok=True);os.makedirs(a.out,exist_ok=True)
    data={};unit={r['file']:float(r['mm_per_px']) for r in csv.DictReader(open(a.scale))} if a.scale else {}
    if a.kind=='drawing' and not unit:raise SystemExit('drawings need --scale, a CSV with columns file,mm_per_px')
    for n in sorted(os.listdir(a.walls)):
        i,x=os.path.splitext(n)
        if x.lower() not in (blocks.PHOTO if a.kind=='drawing' else blocks.MESH):continue
        p=f'{a.work}/{i}.pkl'
        if not os.path.exists(p):pickle.dump(drawing(os.path.join(a.walls,n),unit[n]) if a.kind=='drawing' else heights(os.path.join(a.walls,n)),open(p,'wb'))
        data[i]=p
    ids=sorted(data);fam=sorted({i.split('__')[0] for i in ids});K=min(a.folds,len(fam))
    if K<2:raise SystemExit('need at least two unrelated reliefs')
    fold={i:fam.index(i.split('__')[0])%K for i in ids};rng=np.random.default_rng(0);J=[(i,data[i],style(a.kind,n+v),float(rng.uniform(6,65)),90000+1000*n+v,a.kind,f'{a.work}/v{n:04d}_{v}.npz') for n,i in enumerate(ids) for v in range(a.views)]
    with mp.get_context('spawn').Pool(a.jobs,initializer=quiet) as P:
        F_=[x for x in P.map(view,J,chunksize=1) if x];z=table(F_,a.work);pickle.dump(z,open(f'{a.work}/meta.pkl','wb'));net=lambda k:f'{a.work}/net{k}.pt';P.map(fitnet,[(k,a.steps,a.work,net(k) if k<K else f'{a.out}/{a.kind}.pt',[i for i in ids if fold[i]!=k]) for k in range(K+1)],chunksize=1)
        for gap in a.gaps.split(','):
            for up in map(int,a.up.split(',')):
                W={k:[i for i in ids if fold[i]==k] for k in range(K)};chunk=lambda s:[(k,W[k][q:q+4],s*1000+100*k+q) for k in W for q in range(0,len(W[k]),4)];D=collections.defaultdict(list)
                for k,o in P.imap_unordered(patches,[(k,gap,up,w,data,a.kind,net(k),s) for k,w,s in chunk(1)]):D[k]+=o
                M={k:joins.fitm([x for q in D if q!=k for x in D[q]]) for k in D};E=collections.defaultdict(list)
                for k,X,y in P.imap_unordered(pairs,[(k,gap,up,w,data,a.kind,net(k),s,M[k]) for r in(2,3) for k,w,s in chunk(r) if k in M]):E[k].append((X,y))
                Y=[];Q=[]
                for k in E:C=joins.fit2([x for q in E if q!=k for x in E[q]]);Y+=[y for _,y in E[k]];Q+=[joins.p2(C,X) for X,_ in E[k]]
                Y,Q=np.concatenate(Y),np.concatenate(Q);print(f'{gap} gap, up {"known" if up else "unknown"}: average precision on unseen reliefs {joins.average_precision(Y,Q):.3f}; '+', '.join(f'at {t} confidence {int((Q>=t).sum())} placements, {Y[Q>=t].mean() if (Q>=t).any() else 0:.0%} right' for t in(.5,.8,.9)),flush=True);pickle.dump((joins.fitm([x for q in D for x in D[q]]),joins.fit2([x for q in E for x in E[q]])),open(f'{a.out}/{a.kind}_{gap}_{up}.pkl','wb'))
if __name__=='__main__':main()
