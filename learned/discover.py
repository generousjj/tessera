"""Rank joins and small assemblies for the open fragments, then update the gallery."""
from multi import *
from pathlib import Path
SITE=Path(__file__).resolve().parent.parent/'site/index.html'
SKIP={'RPf_00784','RPf_00786','RPf_00789'}   # broken scans, only slivers of the surface survive
f=[x for x in flat(pickle.load(open('prep/open.pkl','rb'))) if x['id'] not in SKIP];Es=[]
for p in sorted(glob.glob('out/both_*.pt')):e=Enc('both');e.load_state_dict(torch.load(p));Es.append(embed(e.eval(),f))
q=len(Es)**.5;E=[(torch.cat([x[i][0] for x in Es],1)/q,torch.cat([x[i][1] for x in Es],1)/q) for i in range(len(f))]
hb=hubs(E);ed=edges(E,hb,f,pairz(E,hb,f),ranker(None),220);d={}
for s,p,i,j,r,t in ed:
    if (i,j) not in d or p>d[i,j][1]:d[i,j]=(s,p,r,t)
rows=[]
for (i,j),(s,p,r,t) in sorted(d.items(),key=lambda x:-x[1][1]):
    a,b=f[i]['box'],f[j]['box'];z=t-(a[0]+1j*a[1])+r*(b[0]+1j*b[1]);rows.append([round(100*p,1),f[i]['id'],f[j]['id'],float(np.angle(r)),float(z.real),float(z.imag),round(s,2)])
json.dump(rows,open('open_pairs.json','w'))
at,mem,_=assemble(f,ed,.5,1.5,6);json.dump([[f[i]['id'] for i in m] for m in mem.values() if len(m)>2],open('open_groups.json','w'))
h=SITE.read_text();k='const [images,pairs]=';i=h.index(k)+len(k);_,n=json.JSONDecoder().raw_decode(h[i:]);SITE.write_text(h[:i]+json.dumps([{},rows])+h[i+n:])
print(len(rows),'candidates');[print(n+1,*r[:3],'pair',r[6]) for n,r in enumerate(rows[:12])]
