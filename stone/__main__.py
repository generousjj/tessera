"python -m stone FOLDER --out results   (see README)"
import argparse
import csv
import html
import json
import multiprocessing as mp
import os
import pickle
import cv2 as cv
import numpy as np
import torch
from . import blocks,joins,net as N,place
HERE=os.path.dirname(os.path.abspath(__file__));G={}
def weights(kind,gap,up,folder=None):
    d=folder or os.environ.get('STONE_WEIGHTS') or f'{HERE}/weights';n=N.Enc3();n.load_state_dict(torch.load(f'{d}/{kind}.pt',weights_only=True));p=f'{d}/{kind}_{gap}_{int(up)}.pkl'
    if not os.path.exists(p):raise SystemExit(f'no trained ranking for {kind}, gap {gap}, up {"known" if up else "unknown"} (looked for {p})')
    return n.eval(),pickle.load(open(p,'rb'))
def quiet():
    "one thread per process. set before forking: forking after threads have run can hang"
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(1);cv.setNumThreads(1);G['limit']=threadpool_limits(1)
def one(i):
    "try the likely partners of block i"
    f,E,hb,S,rk,M,top=[G[k] for k in('f','E','hb','S','rk','M','top')];A=place.Asm([i],f,E,hb);o=[]
    for j in np.flatnonzero((rk[i]<top)|(rk[:,i]<top)):
        j=int(j)
        if j==i:continue
        X,P=place.fitasm(A,E,hb,f,j);p=joins.pr(M,X)
        for b in np.argsort(-p)[:3]:o.append((i,j,float(p[b]),complex(P[b][0]),complex(P[b][1]),X[b],float(S[i,j]),int(rk[i,j]),int(rk[j,i])))
    return o
def match(f,kind,gap='small',up=False,top=16,jobs=None,folder=None):
    "f: described blocks. returns every proposed placement with its confidence"
    quiet();place.configure(gap,up);n,(M,C)=weights(kind,gap,up,folder);E=N.embed3(n,f,up);hb=N.hubs(E);S=np.array(N.scores(E,hb,1.));np.fill_diagonal(S,-99);rk=np.argsort(np.argsort(-S,1),1);G.update(f=f,E=E,hb=hb,S=S,rk=rk,M=M,top=top)
    jobs=jobs or os.cpu_count()
    if jobs>1:
        with mp.get_context('fork').Pool(jobs) as p:o=[x for r in p.imap(one,range(len(f)),chunksize=1) for x in r]
    else:o=[x for i in range(len(f)) for x in one(i)]
    return joins.edges(o,joins.p2(C,joins.feats(o))) if o else {}
def draw(f,parts,px=900,pad=30):
    "picture of placed blocks"
    parts=list(parts.items());Z=[joins.C(f[m]['pts'])*r+T for m,(r,T) in parts];z=np.concatenate(Z);lo=complex(z.real.min(),z.imag.min());w,h=np.ptp(z.real),np.ptp(z.imag);s=min(3.,px/max(w,h));O=np.full((int(h*s)+2*pad,int(w*s)+2*pad,3),58,np.float32)
    for (m,(r,T)),_ in zip(parts,Z):
        t=(T-lo)*s;A=np.float32([[r.real*s,-r.imag*s,t.real+pad],[r.imag*s,r.real*s,t.imag+pad]]);sz=(O.shape[1],O.shape[0]);k=f[m]['mask'].astype(np.float32);c=cv.warpAffine(f[m]['picture'].astype(np.float32)*k[...,None],A,sz);k=cv.warpAffine(k,A,sz)[...,None];O=O*(1-k)+c
    O=O.clip(0,255).astype(np.uint8).copy()
    for (m,(r,T)),z in zip(parts,Z):c=(z.mean()-lo)*s;cv.putText(O,os.path.splitext(f[m]['id'])[0][-14:],(int(c.real+pad-30),int(c.imag+pad)),0,.6,(0,0,0),4,cv.LINE_AA);cv.putText(O,os.path.splitext(f[m]['id'])[0][-14:],(int(c.real+pad-30),int(c.imag+pad)),0,.6,(90,230,255),1,cv.LINE_AA)
    return O
def report(f,U,cl,out,shown=40):
    os.makedirs(f'{out}/img',exist_ok=True);e=html.escape;P=lambda x:round(100*x);inp=lambda m,r,T:dict(block=f[m]['id'],turn_deg=round(float(np.degrees(np.angle(r))),2),shift=[round(T.real,1),round(T.imag,1)])
    cs=sorted((m for m in cl.values() if len(m)>1),key=len,reverse=True);H=['<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Proposed joins</title><style>:root{color-scheme:light dark}body{font:16px/1.5 system-ui,sans-serif;max-width:60rem;margin:auto;padding:16px}img{max-width:100%;border-radius:6px}figure{margin:0 0 28px}</style><h1>Proposed joins</h1><p>These are suggestions for an expert to check against the stones, not confirmed joins.</p>'];J=dict(note='position = turn(point*scale) + shift, with point in the pixels of the original photo (for a 3D scan: its own units, seen face-on, measured from the top left of the block) and scale from blocks',blocks={x['id']:round(x['scale'],5) for x in f},clusters=[],pairs=[])
    H.append(f'<h2>Clusters ({len(cs)})</h2>')
    for n,m in enumerate(cs):cv.imwrite(f'{out}/img/cluster{n+1}.jpg',draw(f,m),[1,88]);J['clusters'].append([inp(k,*p) for k,p in m.items()]);H.append(f'<figure><img loading=lazy src="img/cluster{n+1}.jpg" alt=""><figcaption>Cluster {n+1}: {e(", ".join(f[k]["id"] for k in m))}</figcaption></figure>')
    L=sorted(((x[0],i,j,x[1],x[2]) for (i,j),v in U.items() for x in v[:1]),reverse=True);H.append('<h2>Best pairs</h2>')
    for p,i,j,r,T in L:J['pairs'].append(dict(confidence=round(p,3),fixed=f[i]['id'],**{('moved' if k=='block' else k):v for k,v in inp(j,r,T).items()}))
    for n,(p,i,j,r,T) in enumerate(L[:shown]):cv.imwrite(f'{out}/img/pair{n+1}.jpg',draw(f,{i:(1+0j,0j),j:(r,T)},600),[1,88]);H.append(f'<figure><img loading=lazy src="img/pair{n+1}.jpg" alt=""><figcaption>{e(f[i]["id"])} + {e(f[j]["id"])}: {P(p)}% confidence</figcaption></figure>')
    json.dump(J,open(f'{out}/results.json','w'),indent=1);open(f'{out}/report.html','w').write('\n'.join(H));return cs,L
def main():
    quiet()
    a=argparse.ArgumentParser(prog='python -m stone',description='Propose joins between carved stone blocks.');a.add_argument('folder',help='photos (PNG with transparent background is best) or 3D scans (GLB, OBJ, PLY, STL), one block per file');a.add_argument('--out',default='results');a.add_argument('--up',action='store_true',help='every block is already the right way up, for example because its inscription is readable');a.add_argument('--gap',choices=['small','medium','large'],default='small',help='missing stone between neighbours: about 4%%, 12%% or 24%% of a block width');a.add_argument('--scale',help='CSV with columns file,mm_per_px, needed when photos are not all at one scale');a.add_argument('--sure',type=float,default=.8,help='confidence needed to build clusters (0-1)');a.add_argument('--jobs',type=int);a=a.parse_args()
    ps=sorted(os.path.join(a.folder,x) for x in os.listdir(a.folder) if os.path.splitext(x)[1].lower() in blocks.MESH+blocks.PHOTO);unit={r['file']:float(r['mm_per_px']) for r in csv.DictReader(open(a.scale))} if a.scale else None
    if unit and (miss:=[os.path.basename(p) for p in ps if os.path.basename(p) not in unit]):raise SystemExit('no scale given for: '+', '.join(miss[:10]))
    f=blocks.load(ps,unit)
    if len(f)<2:raise SystemExit('need at least two readable blocks')
    kind='scan' if os.path.splitext(f[0]['id'])[1].lower() in blocks.MESH else 'photo';print(f'{len(f)} blocks ({kind})');U=match(f,kind,a.gap,a.up,jobs=a.jobs);cl,_=joins.build(U,[joins.C(x['pts']) for x in f],a.sure);cs,L=report(f,U,cl,a.out);print(f'{len(cs)} clusters covering {sum(map(len,cs))} blocks; {len(L)} pairs. open {a.out}/report.html')
if __name__=='__main__':main()
