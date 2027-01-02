"python -m look.shortlist FOLDER --out shortlist : for every block, its most likely neighbours, drawn in place, for an expert to check"
import argparse
import csv
import html
import json
import multiprocessing as mp
import os
import cv2 as cv
import numpy as np
import torch
from stone import __main__ as S,blocks,joins,net as N
from . import lines
from .net import Look2,SA,SB,both
from .render import MINO,U,props,small
PX=1.18        # working scale, px per mm
HERE=os.path.dirname(os.path.abspath(__file__));G={}
def load(ps,mm):
    "every block at the working scale: name, picture, darkness 0-255, mask"
    o=[]
    for p in ps:
        n=os.path.basename(p)
        try:a,m=blocks.read_photo(p)
        except ValueError as e:print('skipped',n,e);continue
        f=mm.get(n,mm.get('*'))*PX
        if abs(f-1)>.01:s=(max(8,round(a.shape[1]*f)),max(8,round(a.shape[0]*f)));a=cv.resize(a,s,interpolation=cv.INTER_AREA if f<1 else cv.INTER_CUBIC);m=cv.resize(m,s,interpolation=cv.INTER_NEAREST)
        y,x=np.nonzero(m);a=a[y.min():y.max()+1,x.min():x.max()+1];m=m[y.min():y.max()+1,x.min():x.max()+1];z=cv.cvtColor(a,cv.COLOR_BGR2GRAY);o.append((n,a,z,m.astype(np.uint8)))
    return o
def start(f,B,L,M,bg,step):
    torch.set_num_threads(1);cv.setNumThreads(1);d=torch.load(f,weights_only=True,map_location='cpu');n=Look2(w=tuple(d['width']));n.load_state_dict(d['net']);G.update(net=n.eval(),B=B,L=L,M=M,bg=bg,step=step)
@torch.no_grad()
def look(i):
    "every way another block could sit below or to the right of block i. returns net score, line score, i, j, x, y"
    B,L,M=G['B'],G['L'],G['M'];o=[]
    for v in(True,False):
        R=[]
        for j in range(len(B)):
            if j==i:continue
            P=props(B[i][1],B[j][1],G['step'],MINO,.94,v)
            if len(P):R+=[(j,int(x),int(y)) for x,y,*_ in P]         # uneven gaps too: on worn blocks 4 in 10 true joins have one
        sc=[]
        for q in range(0,len(R),256):
            r=R[q:q+256];a=np.zeros((len(r),3,SA,SA),np.float32);b=np.zeros((len(r),3,SB,SB),np.float32)
            for k,(j,x,y) in enumerate(r):both(B[i],B[j],x+(0 if v else 2),y+(2 if v else 0),v,a[k],b[k])
            sc+=G['net'](torch.from_numpy(a),torch.from_numpy(b),torch.full((len(r),),v)).tolist()
        c={}
        for k in np.argsort(-np.array(sc)) if sc else []:
            j,x,y=R[k];h=c.setdefault(j,[])
            if len(h)<3 and all(abs(x-p)+abs(y-q)>8 for p,q in h):h.append((x,y));o.append((sc[k],lines.carry(L[i],M[i],L[j],M[j],x*U,y*U,G['bg']),i,j,x*U,y*U,v))
    return o
def soft(K,n):
    "a placement counts for less if the same side of either block likes many others just as much"
    s=np.zeros(len(K))
    for v in(True,False):
        q=[k for k,x in enumerate(K) if x[6]==v];m=np.full((n,n),-8.)
        for k in q:x=K[k];m[x[2],x[3]]=max(m[x[2],x[3]],x[0])
        r=np.log(np.exp(m).sum(1)+1e-3);c=np.log(np.exp(m).sum(0)+1e-3)
        for k in q:x=K[k];s[k]=2*x[0]-r[x[2]]-c[x[3]]
    return s
def tail(s):
    "how unusual a pair is among all pairs: about 7 for one in a thousand"
    n=len(s);o=s.copy();np.fill_diagonal(o,-1e9);r=np.argsort(np.argsort(o.ravel()+1e-9*np.random.default_rng(0).random(n*n))).reshape(n,n)/n/n;return -np.log(1-np.clip(r,1e-6,1)*(1-1e-6)+1e-5)
def rank(F,net,step=2,jobs=None,edges=True,mm=None,log=print):
    "returns total score, the separate checks, and the best position of each pair (px, j relative to i)"
    n=len(F);B=[small(z.astype(np.float32)/255,m) for _,_,z,m in F];M=[m>0 for *_,m in F];L=[lines.segs(z,m,lines.damage(z,m)) for (_,_,z,_),m in zip(F,M)];bg=lines.background(L,M);K=[];jobs=jobs or os.cpu_count()
    with mp.get_context('spawn').Pool(jobs,start,(net,B,L,M,bg,step)) as P:
        for k,x in enumerate(P.imap_unordered(look,range(n))):
            K+=x
            if (k+1)%25==0:log(f'looked at {k+1} of {n} blocks',flush=True)
    s=soft(K,n);A=np.full((n,n),-30.);C=A.copy();pos={};best={}
    for x,a in zip(K,s):
        i,j=x[2],x[3];A[i,j]=A[j,i]=max(A[i,j],a);C[i,j]=C[j,i]=max(C[i,j],x[1]);q=x[0]+np.sign(x[1])*abs(x[1])**.5;k=(min(i,j),max(i,j))
        if q>best.get(k,-99):best[k]=q;g=1 if i<j else -1;pos[k]=(g*x[4],g*x[5])
    V={'picture':tail(A),'lines':tail(C)}
    if edges:V['edges']=tail(strips(F,jobs))
    return sum(V.values()),V,pos
def strips(F,jobs):
    "the edge matcher from stone/, on the same blocks"
    import tempfile
    n=len(F)
    with tempfile.TemporaryDirectory() as d:
        ps=[]
        for k,(_,a,_,m) in enumerate(F):p=f'{d}/{k:05}.png';cv.imwrite(p,np.dstack([a,m*255]));ps.append(p)
        f=blocks.load(ps)
    S.quiet();net,_=S.weights('photo','small',True);S.place.configure('small',True);E=N.embed3(net,f,True);t=np.array(N.scores(E,N.hubs(E),1.));t=(t+t.T)/2;w=[int(x['id'][:5]) for x in f];o=np.full((n,n),-50.);o[np.ix_(w,w)]=1e-4*(t-t.min())
    for (i,j),v in S.match(f,'photo','small',True,top=16,jobs=jobs).items():a,b=w[i],w[j];o[a,b]=o[b,a]=max(o[a,b],v[0][0]+1e-4*(t[i,j]-t.min()))
    return o
def draw(F,i,j,p,px=520):
    "block i, with j in place beside it in a warmer tint"
    a,ma,b,mb=F[i][1],F[i][3],F[j][1],F[j][3];x,y=p;x0,y0=min(0,x),min(0,y);w=max(a.shape[1],x+b.shape[1])-x0;h=max(a.shape[0],y+b.shape[0])-y0;O=np.full((h,w,3),92,np.uint8)
    for I,m,X,Y,c in((b,mb,x-x0,y-y0,(200,228,255)),(a,ma,-x0,-y0,(255,255,255))):v=O[Y:Y+m.shape[0],X:X+m.shape[1]];k=m>0;v[k]=(I[k].astype(np.float32)*np.array(c)/255).astype(np.uint8)
    f=min(1,px/max(h,w));return cv.resize(O,None,fx=f,fy=f,interpolation=cv.INTER_AREA)
CSS=""":root{color-scheme:light dark;--line:#8886}body{font:16px/1.5 system-ui,sans-serif;max-width:72rem;margin:auto;padding:16px}h2{margin:36px 0 8px;border-top:1px solid var(--line);padding-top:16px}nav{columns:6rem;font-size:15px}.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,290px),1fr));gap:16px}figure{margin:0;border:1px solid var(--line);border-radius:8px;padding:10px}figure img{width:100%;height:230px;object-fit:contain;background:#5c5c5c;border-radius:4px}figcaption b{font-size:17px}small{display:block;opacity:.75}button{font:inherit;padding:6px 12px;margin:6px 6px 0 0;border:1px solid var(--line);border-radius:6px;background:none;color:inherit;min-height:40px}button[aria-pressed=true]{background:#1f6f54;color:#fff}button.no[aria-pressed=true]{background:#8d3a2b}"""
JS="""const k='shortlist:'+document.title+location.pathname;let d={};try{d=JSON.parse(localStorage.getItem(k))||{}}catch(e){}
const show=()=>document.querySelectorAll('button[data-p]').forEach(b=>b.setAttribute('aria-pressed',d[b.dataset.p]===b.dataset.v));
document.addEventListener('click',e=>{const b=e.target.closest('button');if(!b)return;if(b.dataset.p){d[b.dataset.p]===b.dataset.v?delete d[b.dataset.p]:d[b.dataset.p]=b.dataset.v;try{localStorage.setItem(k,JSON.stringify(d))}catch(e){}show()}
else if(b.id==='save'){const q=s=>'"'+s.replace(/"/g,'""')+'"',t='block,neighbour,verdict\\n'+Object.entries(d).map(([p,v])=>[...JSON.parse(p).map(q),v].join(',')).join('\\n'),a=document.createElement('a');a.href=URL.createObjectURL(new Blob([t],{type:'text/csv'}));a.download='verdicts.csv';a.click()}});show()"""
def page(F,T,V,pos,out,top,name):
    os.makedirs(f'{out}/img',exist_ok=True);e=html.escape;n=len(F);nm=[os.path.splitext(f[0])[0] for f in F];T=T.copy();np.fill_diagonal(T,-1e9);R={k:np.argsort(np.argsort(-np.where(np.eye(n,dtype=bool),-1e9,v),1),1) for k,v in V.items()};few=max(1,min(10,n//15));rows=[];H=[f'<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>{e(name)}</title><style>{CSS}</style><h1>{e(name)}</h1><p>The {top} most likely neighbours of each block, best first. <b>These are suggestions to check against the stones, not confirmed joins. Most are wrong.</b> The block itself is white and the suggested neighbour is tinted.</p><p>Mark the ones you have judged, then save your verdicts as a file.</p><button id=save>Save verdicts</button><nav>'+''.join(f'<a href="#b{i}">{e(x)}</a><br>' for i,x in enumerate(nm))+'</nav>']
    for i in range(n):
        H.append(f'<h2 id=b{i}>{e(nm[i])}</h2><div class=g>')
        for r,j in enumerate([j for j in np.argsort(-T[i]) if (min(i,j),max(i,j)) in pos][:top]):
            j=int(j);a,b=min(i,j),max(i,j);x,y=pos[a,b];x,y=(x,y) if i<j else (-x,-y);im=f'img/{i}_{j}.jpg';cv.imwrite(f'{out}/{im}',draw(F,i,j,(x,y)),[1,82]);ag=[k for k in R if R[k][i,j]<few];side=('below' if y>0 else 'above') if abs(y)/max(1,F[i][3].shape[0]+F[j][3].shape[0])>abs(x)/max(1,F[i][3].shape[1]+F[j][3].shape[1]) else ('to the right' if x>0 else 'to the left');key=e(json.dumps([nm[a],nm[b]]),quote=True);why='Ranked highly by: '+', '.join(ag) if ag else 'No single check ranks it highly'
            rows.append([nm[i],r+1,nm[j],round(float(T[i,j]),2),round(x/PX),round(y/PX),' '.join(ag)]);H.append(f'<figure><img loading=lazy src="{im}" alt="{e(nm[i])} with {e(nm[j])} {side}"><figcaption><b>{r+1}. {e(nm[j])}</b> {side}<small>{why}</small><button data-p="{key}" data-v=plausible>Plausible</button><button class=no data-p="{key}" data-v=no>No</button></figcaption></figure>')
        H.append('</div>')
    H.append(f'<script>{JS}</script></html>');open(f'{out}/index.html','w').write('\n'.join(H))
    with open(f'{out}/shortlist.csv','w',newline='') as f:w=csv.writer(f);w.writerow(['block','rank','neighbour','score','right_mm','down_mm','supported_by']);w.writerows(rows)
    return rows
def main():
    a=argparse.ArgumentParser(prog='python -m look.shortlist',description='List the most likely neighbours of every block.');a.add_argument('folder',help='one drawing per block, right way up, dark lines on white, PNG with transparent background');g=a.add_mutually_exclusive_group(required=True);g.add_argument('--mm-per-px',type=float,help='size of one pixel on the real stone');g.add_argument('--scale',help='CSV with columns file,mm_per_px');a.add_argument('--out',default='shortlist');a.add_argument('--top',type=int,default=10);a.add_argument('--name',default='Block shortlist');a.add_argument('--net',default=f'{HERE}/weights/look.pt');a.add_argument('--jobs',type=int);a.add_argument('--step',type=int,default=2,help='1 is slower and finer');a.add_argument('--no-edges',action='store_true',help='skip the edge matcher');a=a.parse_args()
    ps=sorted(os.path.join(a.folder,x) for x in os.listdir(a.folder) if os.path.splitext(x)[1].lower() in blocks.PHOTO);mm={r['file']:float(r['mm_per_px']) for r in csv.DictReader(open(a.scale))} if a.scale else {'*':a.mm_per_px}
    if a.scale and (miss:=[os.path.basename(p) for p in ps if os.path.basename(p) not in mm]):raise SystemExit('no scale given for: '+', '.join(miss[:10]))
    F=load(ps,mm)
    if len(F)<2:raise SystemExit('need at least two readable blocks')
    print(len(F),'blocks',flush=True);T,V,pos=rank(F,a.net,a.step,a.jobs,not a.no_edges);page(F,T,V,pos,a.out,a.top,a.name);print(f'open {a.out}/index.html')
if __name__=='__main__':main()
