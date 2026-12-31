"""Measure retrieval of known neighbors, without using pose labels."""
from pathlib import Path
import json,zipfile,sys,tempfile,subprocess
root=Path(__file__).resolve().parent
results=[]
with zipfile.ZipFile(sys.argv[1]) as src:
 names=set(src.namelist())
 for meta in sorted(n for n in names if n.endswith('/data.json')):
  data=json.loads(src.read(meta))
  ids={f['idx']:Path(f['filename']).stem for f in data['fragments']}
  truth={frozenset([ids[a],ids[b]]) for a,b in data['adjacency']}
  if not truth:continue
  with tempfile.TemporaryDirectory() as wd:
   with zipfile.ZipFile(Path(wd)/'input.zip','w') as dest:
    for name in ids.values():
     dest.writestr(name+'.png',src.read(str(Path(meta).parent/(name+'.png'))))
   for script in ('match.py','refine.py'):
    subprocess.run([sys.executable,root/script,'input.zip'],cwd=wd,check=True,stdout=subprocess.DEVNULL)
   row=dict(group=meta,n=len(ids),neighbors=len(truth))
   for key in ('pairs','refined'):
    rows=json.loads((Path(wd)/(key+'.json')).read_text())
    ranks=[i for i,r in enumerate(rows,1) if frozenset(r[1:3]) in truth]
    row[key]=dict(top10=sum(i<=10 for i in ranks),AP=sum(j/i for j,i in enumerate(ranks,1))/len(truth))
   print(row,flush=True);results.append(row)
   Path('metrics.json').write_text(json.dumps(results,indent=2))
