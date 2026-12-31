"""Local 2D candidate search. Run python match.py path/to/2D_OPEN_DISCOVERY.zip"""
import sys, zipfile, json, base64, pathlib
import numpy as np
import cv2 as cv
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
def load(buf):
 a=cv.imdecode(np.frombuffer(buf,np.uint8),cv.IMREAD_UNCHANGED)
 if a is None or a.ndim!=3 or a.shape[2]!=4: raise ValueError('Expected transparent RGBA PNG')
 mask=(a[:,:,3]>120).astype('uint8')
 x,y,w,h=cv.boundingRect(mask)
 global box; box=[x,y,w,h]
 a=a[y:y+h,x:x+w].copy(); mask=mask[y:y+h,x:x+w].copy()
 c=max(cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)[0],key=cv.contourArea)[:,0].astype(float)
 if cv.contourArea(c.astype("float32"))<100: raise ValueError('Tiny mask')
 s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(np.vstack([c,c[0]]),axis=0),axis=1))]
 t=np.arange(0,s[-1],2.)
 p=np.array([np.interp(t,s,np.r_[v,v[0]]) for v in c.T]).T
 p=gaussian_filter1d(p,1.5,axis=0,mode='wrap')
 blur=lambda b:cv.GaussianBlur(b.astype('float32'),(15,15),4)
 rgb=blur(a[:,:,:3]*mask[:,:,None])/np.maximum(.001,blur(mask)[:,:,None])
 col=rgb[p[:,1].astype(int),p[:,0].astype(int)]
 return a,p[:,0]+1j*p[:,1],col
def windows(p,col,k,rev):
 i=(np.arange(0,len(p),8)[:,None]+np.arange(-k,k+1,2)*( -1 if rev else 1))%len(p)
 z=p[i]; origin=z.mean(1); z=z-origin[:,None]
 axis=z[:,-1]-z[:,0]; axis/=np.maximum(abs(axis),1e-8)
 q=z/axis[:,None]
 colors=col[i]
 desc=np.c_[q.real[:,::4],q.imag[:,::4],colors[:,::4].reshape(len(i),-1)/22]
 return desc,z,origin,colors
def run(path):
 boxes={}; images={}; data=[]
 with zipfile.ZipFile(path) as f:
  files=sorted(n for n in f.namelist() if n.lower().endswith('.png') and '__MACOSX' not in n)
  for n in files:
   name=pathlib.Path(n).stem
   if name in images: raise ValueError('Duplicate ID '+name)
   a,p,col=load(f.read(n))
   boxes[name]=box
   images[name]='data:image/png;base64,'+base64.b64encode(cv.imencode('.png',a)[1]).decode()
   data.append((name,a,p,col))
 pathlib.Path("boxes.json").write_text(json.dumps(boxes))
 print(len(data),'fragments',flush=True)
 best={}
 for k in (16,28,44):
  rows=[(name,a,p,windows(p,col,k,False),windows(p,col,k,True)) for name,a,p,col in data if len(p)>3*k]
  if len(rows)<2:continue
  ds=np.vstack([r[4][0] for r in rows]); tree=cKDTree(ds)
  ids=[(j,l) for j,r in enumerate(rows) for l in range(len(r[4][0]))]
  for i,(name,a,p,(d,z,o,colors),_) in enumerate(rows):
   distances,indices=tree.query(d,k=min(20,len(ds)))
   used=set()
   for t in np.argsort(distances.ravel()):
    u,v=divmod(int(t),indices.shape[1]);j,l=ids[indices[u,v]]
    if j==i or j in used:continue
    used.add(j)
    if len(used)>15:break
    bname,b,bp,_,(_,zz,oo,cc)=rows[j]
    angle=np.angle(np.vdot(zz[l],z[u])); rot=np.exp(1j*angle); shift=o[u]-rot*oo[l]
    err=np.sqrt(np.mean(abs(z[u]-rot*zz[l])**2))
    color=np.mean(abs(colors[u]-cc[l]))
    key=tuple(sorted([name,bname]))
    cost=err+color/18+32/k
    if cost>=best.get(key,[1e9])[0]:continue
    x=bp*rot+shift
    M=np.float32([[rot.real,-rot.imag,shift.real],[rot.imag,rot.real,shift.imag]])
    overlap=np.count_nonzero((cv.warpAffine(b[:,:,3],M,a.shape[1::-1])>120)&(a[:,:,3]>120))
    ratio=overlap/min(np.count_nonzero(a[:,:,3]>120),np.count_nonzero(b[:,:,3]>120))
    if ratio>.035:continue
    cost+=ratio*60
    if cost<best.get(key,[1e9])[0]:
     best[key]=[round(float(cost),3),name,bname,float(angle),float(shift.real),float(shift.imag),round(float(err),2),4*k,round(float(color),1)]
  print('Checked',4*k,'px seams',flush=True)
 if not best:raise ValueError('No candidates. Try more fragments.')
 pathlib.Path("pairs.json").write_text(json.dumps(sorted(best.values())))
 template=pathlib.Path(__file__).with_name('viewer.html').read_text()
 payload=json.dumps([images,sorted(best.values())]).replace('<',r'\u003c')
 pathlib.Path('review.html').write_text(template.replace('/*DATA*/',payload),encoding='utf8')
 print(len(best),'proposed pairs. Open review.html')
if __name__=='__main__':run(sys.argv[1])
